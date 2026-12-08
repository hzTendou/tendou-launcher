#pragma once

/**
 * Tendou Launcher — Expert Atlas (Persistent MoE Usage, Domain Affinity & L-1 -> L Co-Occurrence).
 *
 * Header-only C++17 (MSVC + GCC 14 clean):
 *   - Tracks per-(layer, expert) EMA routing heat (0.995 decay), activation counts,
 *     4-domain histogram (prose/code/tool_json/reasoning), and L-1 -> L top-8 co-occurrence.
 *   - Persists versioned binary .atlas_usage files atomically with FNV-1a integrity check.
 *   - Ranks warm experts for VRAM/RAM preloading and predicts L+1 / L+2 transitions.
 *   - Exports Colibri-style Expert Atlas JSON analytics (normalized Shannon entropy, role,
 *     dominant domain, per-layer concentration score).
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#endif

namespace atlas {

class ExpertAtlas {
public:
    static constexpr int      MAX_LAYERS  = 128;
    static constexpr int      MAX_EXPERTS = 512;
    static constexpr int      NUM_DOMAINS = 4; // 0=prose, 1=code, 2=tool_json, 3=reasoning
    static constexpr int      TOP_COOC    = 8;
    static constexpr uint32_t FILE_VERSION = 1u;
    static constexpr float    EMA_DECAY   = 0.995f;
    static constexpr double   SPECIALIST_ENTROPY_THRESHOLD = 0.65;

    static constexpr uint64_t FNV1A_OFFSET = 14695981039346656037ULL;
    static constexpr uint64_t FNV1A_PRIME  = 1099511628211ULL;

    struct ExpertRecord {
        float    ema_heat = 0.0f;
        uint64_t count = 0;
        uint64_t last_epoch = 0;
        uint64_t ema_epoch = 0; // In-memory lazy decay epoch (omitted from 84B wire format)
        uint32_t domain_counts[NUM_DOMAINS] = {0u, 0u, 0u, 0u};
        uint16_t cooc_next_ids[TOP_COOC] = {
            0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu,
            0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu
        };
        uint32_t cooc_next_counts[TOP_COOC] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    };

    struct WarmExpert {
        int      layer  = 0;
        int      expert = 0;
        float    score  = 0.0f;
        uint64_t count  = 0;
    };

    static const char * domain_name(int domain_id) noexcept {
        switch (domain_id) {
            case 0: return "prose";
            case 1: return "code";
            case 2: return "tool_json";
            case 3: return "reasoning";
            default: return "unknown";
        }
    }

    ExpertAtlas() = default;

    ExpertAtlas(int n_layers, int n_experts, uint64_t model_fingerprint = 0) {
        init(n_layers, n_experts, model_fingerprint);
    }

    ExpertAtlas(const ExpertAtlas &) = delete;
    ExpertAtlas & operator=(const ExpertAtlas &) = delete;

    void init(int n_layers, int n_experts, uint64_t model_fingerprint = 0) {
        const int clamped_layers  = std::max(0, std::min(n_layers, MAX_LAYERS));
        const int clamped_experts = std::max(0, std::min(n_experts, MAX_EXPERTS));
        for (int l = 0; l < MAX_LAYERS; ++l) {
            std::lock_guard<std::mutex> lk(layer_mutex_[l]);
            layer_decay_epoch_[size_t(l)] = 0ULL;
            if (l < clamped_layers) {
                layer_records_[l].assign(size_t(clamped_experts), ExpertRecord{});
            } else {
                layer_records_[l].clear();
            }
        }
        std::lock_guard<std::mutex> slk(step_mutex_);
        n_layers_.store(clamped_layers, std::memory_order_release);
        n_experts_.store(clamped_experts, std::memory_order_release);
        model_fingerprint_.store(model_fingerprint, std::memory_order_release);
        total_tokens_.store(0ULL, std::memory_order_release);
        epoch_.store(0ULL, std::memory_order_release);
        last_layer_seen_ = -1;
        step_primed_ = false;
    }

    void reset() {
        init(n_layers_.load(std::memory_order_acquire),
             n_experts_.load(std::memory_order_acquire),
             model_fingerprint_.load(std::memory_order_acquire));
    }

    void set_model_fingerprint(uint64_t fp) noexcept {
        model_fingerprint_.store(fp, std::memory_order_release);
    }

    uint64_t model_fingerprint() const noexcept {
        return model_fingerprint_.load(std::memory_order_acquire);
    }

    int n_layers() const noexcept {
        return n_layers_.load(std::memory_order_acquire);
    }

    int n_experts() const noexcept {
        return n_experts_.load(std::memory_order_acquire);
    }

    uint64_t total_tokens() const noexcept {
        return total_tokens_.load(std::memory_order_acquire);
    }

    uint64_t epoch() const noexcept {
        return epoch_.load(std::memory_order_acquire);
    }

    void advance_token(uint64_t n_tokens = 1) {
        if (n_tokens == 0) {
            return;
        }
        std::lock_guard<std::mutex> slk(step_mutex_);
        total_tokens_.fetch_add(n_tokens, std::memory_order_relaxed);
        epoch_.fetch_add(1ULL, std::memory_order_relaxed);
        step_primed_ = true;
    }

    void record_layer_routing(
            int layer,
            const int * experts,
            int k,
            int domain_id,
            const int * prev_layer_experts = nullptr,
            int prev_k = 0) {
        if (layer < 0 || layer >= MAX_LAYERS || experts == nullptr || k <= 0) {
            return;
        }

        int max_e = 0;
        for (int i = 0; i < k; ++i) {
            if (experts[i] >= 0 && experts[i] < MAX_EXPERTS) {
                max_e = std::max(max_e, experts[i] + 1);
            }
        }
        if (prev_layer_experts != nullptr && prev_k > 0) {
            for (int i = 0; i < prev_k; ++i) {
                if (prev_layer_experts[i] >= 0 && prev_layer_experts[i] < MAX_EXPERTS) {
                    max_e = std::max(max_e, prev_layer_experts[i] + 1);
                }
            }
        }
        if (max_e == 0) {
            return;
        }

        uint64_t cur_epoch = 0;
        {
            std::lock_guard<std::mutex> slk(step_mutex_);
            if (step_primed_) {
                step_primed_ = false;
            } else if (last_layer_seen_ < 0 || layer <= last_layer_seen_) {
                total_tokens_.fetch_add(1ULL, std::memory_order_relaxed);
                epoch_.fetch_add(1ULL, std::memory_order_relaxed);
            }
            last_layer_seen_ = layer;
            cur_epoch = epoch_.load(std::memory_order_relaxed);
        }

        atomic_max(n_layers_, layer + 1);
        atomic_max(n_experts_, max_e);
        const int target_experts = n_experts_.load(std::memory_order_acquire);

        // Update L-1 -> L co-occurrence first (never hold two layer mutexes simultaneously).
        if (prev_layer_experts != nullptr && prev_k > 0 && layer > 0) {
            const int prev_layer = layer - 1;
            std::lock_guard<std::mutex> plk(layer_mutex_[prev_layer]);
            auto & prev_recs = layer_records_[prev_layer];
            if (int(prev_recs.size()) < target_experts) {
                prev_recs.resize(size_t(target_experts));
            }
            for (int pi = 0; pi < prev_k; ++pi) {
                const int pe = prev_layer_experts[pi];
                if (pe < 0 || pe >= target_experts) {
                    continue;
                }
                ExpertRecord & prec = prev_recs[size_t(pe)];
                for (int ci = 0; ci < k; ++ci) {
                    const int ce = experts[ci];
                    if (ce < 0 || ce >= target_experts) {
                        continue;
                    }
                    update_cooc_slot(prec, static_cast<uint16_t>(ce));
                }
            }
        }

        // Update current layer EMA heat lazily in O(K) instead of sweeping all MAX_EXPERTS.
        std::lock_guard<std::mutex> lk(layer_mutex_[layer]);
        auto & recs = layer_records_[layer];
        if (int(recs.size()) < target_experts) {
            recs.resize(size_t(target_experts));
        }

        const uint64_t l_ep = ++layer_decay_epoch_[size_t(layer)];
        const bool valid_dom = (domain_id >= 0 && domain_id < NUM_DOMAINS);
        for (int i = 0; i < k; ++i) {
            const int e = experts[i];
            if (e < 0 || e >= target_experts) {
                continue;
            }
            ExpertRecord & rec = recs[size_t(e)];
            rec.ema_heat = effective_ema_heat(rec, l_ep) + 1.0f;
            rec.ema_epoch = l_ep;
            rec.count += 1ULL;
            rec.last_epoch = cur_epoch;
            if (valid_dom && rec.domain_counts[domain_id] < UINT32_MAX) {
                rec.domain_counts[domain_id] += 1u;
            }
        }
    }

    bool save_atomic(const std::string & path) const {
        if (path.empty()) {
            return false;
        }

        const int nl = std::max(0, std::min(n_layers_.load(std::memory_order_acquire), MAX_LAYERS));
        const int ne = std::max(0, std::min(n_experts_.load(std::memory_order_acquire), MAX_EXPERTS));
        const uint64_t fp = model_fingerprint_.load(std::memory_order_acquire);
        const uint64_t tokens = total_tokens_.load(std::memory_order_acquire);
        const uint64_t ep = epoch_.load(std::memory_order_acquire);

        static constexpr size_t kHeaderBytes = 40;
        static constexpr size_t kRecordBytes = 84;
        static constexpr size_t kChecksumBytes = 8;

        const size_t payload_bytes = kHeaderBytes + size_t(nl) * size_t(ne) * kRecordBytes;
        std::vector<uint8_t> buf(payload_bytes + kChecksumBytes, 0);

        // Header: magic(4) + version(4) + fp(8) + n_layers(4) + n_experts(4) + total_tokens(8) + epoch(8)
        size_t pos = 0;
        std::memcpy(buf.data() + pos, "ATLU", 4); pos += 4;
        write_u32_le(buf.data() + pos, FILE_VERSION); pos += 4;
        write_u64_le(buf.data() + pos, fp); pos += 8;
        write_u32_le(buf.data() + pos, static_cast<uint32_t>(nl)); pos += 4;
        write_u32_le(buf.data() + pos, static_cast<uint32_t>(ne)); pos += 4;
        write_u64_le(buf.data() + pos, tokens); pos += 8;
        write_u64_le(buf.data() + pos, ep); pos += 8;

        for (int l = 0; l < nl; ++l) {
            std::vector<ExpertRecord> snap;
            uint64_t l_ep = 0ULL;
            {
                std::lock_guard<std::mutex> lk(layer_mutex_[l]);
                snap = layer_records_[l];
                l_ep = layer_decay_epoch_[size_t(l)];
            }
            if (int(snap.size()) < ne) {
                snap.resize(size_t(ne));
            }
            for (int e = 0; e < ne; ++e) {
                const ExpertRecord & rec = snap[size_t(e)];
                write_f32_le(buf.data() + pos, effective_ema_heat(rec, l_ep)); pos += 4;
                write_u64_le(buf.data() + pos, rec.count); pos += 8;
                write_u64_le(buf.data() + pos, rec.last_epoch); pos += 8;
                for (int d = 0; d < NUM_DOMAINS; ++d) {
                    write_u32_le(buf.data() + pos, rec.domain_counts[d]); pos += 4;
                }
                for (int j = 0; j < TOP_COOC; ++j) {
                    write_u16_le(buf.data() + pos, rec.cooc_next_ids[j]); pos += 2;
                }
                for (int j = 0; j < TOP_COOC; ++j) {
                    write_u32_le(buf.data() + pos, rec.cooc_next_counts[j]); pos += 4;
                }
            }
        }

        const uint64_t csum = fnv1a_64(buf.data(), payload_bytes);
        write_u64_le(buf.data() + payload_bytes, csum);

        return write_bytes_atomic(path, buf.data(), buf.size());
    }

    bool load_checked(const std::string & path, uint64_t expected_fingerprint) {
        if (path.empty()) {
            return false;
        }
        std::FILE * fp = std::fopen(path.c_str(), "rb");
        if (!fp) {
            return false;
        }

        if (std::fseek(fp, 0, SEEK_END) != 0) {
            std::fclose(fp);
            return false;
        }
        const long raw_len = std::ftell(fp);
        if (raw_len < 48L) {
            std::fclose(fp);
            return false;
        }
        static constexpr size_t kHeaderBytes = 40;
        static constexpr size_t kRecordBytes = 84;
        static constexpr size_t kChecksumBytes = 8;
        static constexpr size_t kMaxFileBytes =
            kHeaderBytes + size_t(MAX_LAYERS) * size_t(MAX_EXPERTS) * kRecordBytes + kChecksumBytes;

        const size_t file_size = static_cast<size_t>(raw_len);
        if (file_size > kMaxFileBytes) {
            std::fclose(fp);
            return false;
        }
        if (std::fseek(fp, 0, SEEK_SET) != 0) {
            std::fclose(fp);
            return false;
        }

        std::vector<uint8_t> buf(file_size);
        const size_t nread = std::fread(buf.data(), 1, file_size, fp);
        std::fclose(fp);
        if (nread != file_size) {
            return false;
        }

        // Validate header magic, version, dimensions, and fingerprint.
        if (std::memcmp(buf.data(), "ATLU", 4) != 0) {
            return false;
        }
        const uint32_t ver    = read_u32_le(buf.data() + 4);
        const uint64_t file_fp = read_u64_le(buf.data() + 8);
        const uint32_t nl     = read_u32_le(buf.data() + 16);
        const uint32_t ne     = read_u32_le(buf.data() + 20);
        const uint64_t tokens = read_u64_le(buf.data() + 24);
        const uint64_t ep     = read_u64_le(buf.data() + 32);

        if (ver != FILE_VERSION) {
            return false;
        }
        if (nl > static_cast<uint32_t>(MAX_LAYERS) || ne > static_cast<uint32_t>(MAX_EXPERTS)) {
            return false;
        }
        const size_t expected_size = kHeaderBytes + size_t(nl) * size_t(ne) * kRecordBytes + kChecksumBytes;
        if (file_size != expected_size) {
            return false;
        }
        if (expected_fingerprint != 0ULL && file_fp != expected_fingerprint) {
            return false;
        }

        // Validate trailing FNV-1a checksum before touching member state.
        const size_t payload_bytes = file_size - kChecksumBytes;
        const uint64_t expected_csum = read_u64_le(buf.data() + payload_bytes);
        const uint64_t actual_csum = fnv1a_64(buf.data(), payload_bytes);
        if (actual_csum != expected_csum) {
            return false;
        }

        std::vector<std::vector<ExpertRecord>> loaded(
            static_cast<size_t>(nl),
            std::vector<ExpertRecord>(static_cast<size_t>(ne)));
        size_t pos = kHeaderBytes;
        for (uint32_t l = 0; l < nl; ++l) {
            for (uint32_t e = 0; e < ne; ++e) {
                ExpertRecord & rec = loaded[l][e];
                rec.ema_heat = read_f32_le(buf.data() + pos); pos += 4;
                if (!std::isfinite(rec.ema_heat) || rec.ema_heat < 0.0f) {
                    return false;
                }
                rec.count = read_u64_le(buf.data() + pos); pos += 8;
                rec.last_epoch = read_u64_le(buf.data() + pos); pos += 8;
                rec.ema_epoch = ep;
                for (int d = 0; d < NUM_DOMAINS; ++d) {
                    rec.domain_counts[d] = read_u32_le(buf.data() + pos); pos += 4;
                }
                for (int j = 0; j < TOP_COOC; ++j) {
                    rec.cooc_next_ids[j] = read_u16_le(buf.data() + pos); pos += 2;
                }
                for (int j = 0; j < TOP_COOC; ++j) {
                    rec.cooc_next_counts[j] = read_u32_le(buf.data() + pos); pos += 4;
                }
            }
        }

        for (int l = 0; l < MAX_LAYERS; ++l) {
            std::lock_guard<std::mutex> lk(layer_mutex_[l]);
            if (l < static_cast<int>(nl)) {
                layer_records_[l] = std::move(loaded[size_t(l)]);
                layer_decay_epoch_[size_t(l)] = ep;
            } else {
                layer_records_[l].clear();
                layer_decay_epoch_[size_t(l)] = 0ULL;
            }
        }
        std::lock_guard<std::mutex> slk(step_mutex_);
        n_layers_.store(static_cast<int>(nl), std::memory_order_release);
        n_experts_.store(static_cast<int>(ne), std::memory_order_release);
        model_fingerprint_.store(file_fp, std::memory_order_release);
        total_tokens_.store(tokens, std::memory_order_release);
        epoch_.store(ep, std::memory_order_release);
        last_layer_seen_ = -1;
        step_primed_ = false;
        return true;
    }

    std::vector<WarmExpert> get_warm_ranking(
            int domain_id,
            int max_experts_total,
            const std::vector<int> * per_layer_cap = nullptr) const {
        std::vector<WarmExpert> out;
        if (max_experts_total == 0) {
            return out;
        }
        const int nl = std::max(0, std::min(n_layers_.load(std::memory_order_acquire), MAX_LAYERS));
        const int ne = std::max(0, std::min(n_experts_.load(std::memory_order_acquire), MAX_EXPERTS));
        if (nl == 0 || ne == 0) {
            return out;
        }

        const bool valid_dom = (domain_id >= 0 && domain_id < NUM_DOMAINS);

        for (int l = 0; l < nl; ++l) {
            int cap = -1;
            if (per_layer_cap != nullptr && l < static_cast<int>(per_layer_cap->size())) {
                cap = (*per_layer_cap)[size_t(l)];
                if (cap == 0) {
                    continue;
                }
            }

            std::vector<WarmExpert> layer_cands;
            {
                std::lock_guard<std::mutex> lk(layer_mutex_[l]);
                const auto & recs = layer_records_[l];
                const uint64_t l_ep = layer_decay_epoch_[size_t(l)];
                const int limit = std::min(ne, static_cast<int>(recs.size()));
                layer_cands.reserve(size_t(limit));
                for (int e = 0; e < limit; ++e) {
                    const ExpertRecord & rec = recs[size_t(e)];
                    const float heat = effective_ema_heat(rec, l_ep);
                    if (heat <= 0.0f && rec.count == 0ULL) {
                        continue;
                    }
                    uint64_t total_dom = 0ULL;
                    for (int d = 0; d < NUM_DOMAINS; ++d) {
                        total_dom += rec.domain_counts[d];
                    }
                    const float domain_share = (valid_dom && total_dom > 0ULL)
                        ? static_cast<float>(double(rec.domain_counts[domain_id]) / double(total_dom))
                        : 0.0f;
                    const float score = heat * (1.0f + 0.5f * domain_share);
                    layer_cands.push_back(WarmExpert{l, e, score, rec.count});
                }
            }

            std::sort(layer_cands.begin(), layer_cands.end(), [](const WarmExpert & a, const WarmExpert & b) {
                if (a.score != b.score) return a.score > b.score;
                return a.expert < b.expert;
            });

            if (cap > 0 && static_cast<int>(layer_cands.size()) > cap) {
                layer_cands.resize(size_t(cap));
            }
            out.insert(out.end(), layer_cands.begin(), layer_cands.end());
        }

        std::sort(out.begin(), out.end(), [](const WarmExpert & a, const WarmExpert & b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.layer != b.layer) return a.layer < b.layer;
            return a.expert < b.expert;
        });

        if (max_experts_total > 0 && static_cast<int>(out.size()) > max_experts_total) {
            out.resize(size_t(max_experts_total));
        }
        return out;
    }

    int predict_cooccurrence(
            int src_layer,
            const int * active_experts,
            int n_active,
            int dst_layer,
            int * out_ids,
            float * out_conf,
            int max_out) const {
        if (out_ids == nullptr || max_out <= 0) {
            return 0;
        }
        const int nl = std::max(0, std::min(n_layers_.load(std::memory_order_acquire), MAX_LAYERS));
        const int ne = std::max(0, std::min(n_experts_.load(std::memory_order_acquire), MAX_EXPERTS));
        if (src_layer < 0 || dst_layer <= src_layer || dst_layer >= nl || ne <= 0) {
            return 0;
        }

        std::vector<float> cooc_scores(size_t(ne), 0.0f);
        const int hops = dst_layer - src_layer;

        if (active_experts != nullptr && n_active > 0 && hops <= 2) {
            if (hops == 1) {
                accumulate_1hop_locked(src_layer, active_experts, n_active, nullptr, ne, cooc_scores);
            } else {
                // 2-hop: L -> L+1 -> L+2
                std::vector<float> mid_scores(size_t(ne), 0.0f);
                accumulate_1hop_locked(src_layer, active_experts, n_active, nullptr, ne, mid_scores);

                std::vector<std::pair<float, int>> mid_top;
                mid_top.reserve(size_t(ne));
                for (int e = 0; e < ne; ++e) {
                    if (mid_scores[size_t(e)] > 0.0f) {
                        mid_top.emplace_back(mid_scores[size_t(e)], e);
                    }
                }
                if (!mid_top.empty()) {
                    const size_t keep = std::min<size_t>(16, mid_top.size());
                    std::partial_sort(mid_top.begin(), mid_top.begin() + ptrdiff_t(keep), mid_top.end(),
                        [](const auto & a, const auto & b) {
                            if (a.first != b.first) return a.first > b.first;
                            return a.second < b.second;
                        });
                    std::vector<int> mid_ids(keep);
                    std::vector<float> mid_w(keep);
                    for (size_t i = 0; i < keep; ++i) {
                        mid_ids[i] = mid_top[i].second;
                        mid_w[i] = mid_top[i].first;
                    }
                    accumulate_1hop_locked(src_layer + 1, mid_ids.data(), static_cast<int>(keep), mid_w.data(), ne, cooc_scores);
                }
            }
        }

        // Snapshot destination layer ema_heat priors.
        std::vector<float> heat_priors(size_t(ne), 0.0f);
        float max_heat = 0.0f;
        {
            std::lock_guard<std::mutex> lk(layer_mutex_[dst_layer]);
            const auto & dst_recs = layer_records_[dst_layer];
            const uint64_t dst_ep = layer_decay_epoch_[size_t(dst_layer)];
            const int limit = std::min(ne, static_cast<int>(dst_recs.size()));
            for (int e = 0; e < limit; ++e) {
                const float h = effective_ema_heat(dst_recs[size_t(e)], dst_ep);
                heat_priors[size_t(e)] = h;
                if (h > max_heat) {
                    max_heat = h;
                }
            }
        }

        float max_cooc = 0.0f;
        for (float v : cooc_scores) {
            if (v > max_cooc) {
                max_cooc = v;
            }
        }

        std::vector<std::pair<float, int>> ranked;
        ranked.reserve(size_t(ne));
        for (int e = 0; e < ne; ++e) {
            const float cooc_norm = (max_cooc > 0.0f) ? (cooc_scores[size_t(e)] / max_cooc) : 0.0f;
            const float prior_norm = (max_heat > 0.0f) ? (heat_priors[size_t(e)] / max_heat) : 0.0f;
            const float conf = (max_cooc > 0.0f)
                ? (0.80f * cooc_norm + 0.20f * prior_norm)
                : prior_norm;
            if (conf > 0.0f) {
                ranked.emplace_back(conf, e);
            }
        }

        const int count = std::min(max_out, static_cast<int>(ranked.size()));
        if (count <= 0) {
            return 0;
        }
        std::partial_sort(ranked.begin(), ranked.begin() + count, ranked.end(),
            [](const auto & a, const auto & b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });

        for (int i = 0; i < count; ++i) {
            out_ids[i] = ranked[size_t(i)].second;
            if (out_conf != nullptr) {
                out_conf[i] = ranked[size_t(i)].first;
            }
        }
        return count;
    }

    std::string to_json_string(int top_k_per_layer = 16) const {
        const int nl = std::max(0, std::min(n_layers_.load(std::memory_order_acquire), MAX_LAYERS));
        const int ne = std::max(0, std::min(n_experts_.load(std::memory_order_acquire), MAX_EXPERTS));
        const uint64_t fp = model_fingerprint_.load(std::memory_order_acquire);
        const uint64_t tokens = total_tokens_.load(std::memory_order_acquire);
        const uint64_t ep = epoch_.load(std::memory_order_acquire);

        char fp_hex[24];
        std::snprintf(fp_hex, sizeof(fp_hex), "0x%016llx", static_cast<unsigned long long>(fp));

        std::ostringstream os;
        os.setf(std::ios::fixed);
        os.precision(6);

        os << "{\n"
           << "  \"version\": " << FILE_VERSION << ",\n"
           << "  \"model_fingerprint\": " << fp << ",\n"
           << "  \"model_fingerprint_hex\": \"" << fp_hex << "\",\n"
           << "  \"n_layers\": " << nl << ",\n"
           << "  \"n_experts\": " << ne << ",\n"
           << "  \"total_tokens\": " << tokens << ",\n"
           << "  \"epoch\": " << ep << ",\n"
           << "  \"domains\": [\"prose\", \"code\", \"tool_json\", \"reasoning\"],\n"
           << "  \"layers\": [\n";

        const double log_num_domains = std::log(static_cast<double>(NUM_DOMAINS));

        for (int l = 0; l < nl; ++l) {
            std::vector<ExpertRecord> snap;
            uint64_t l_ep = 0ULL;
            {
                std::lock_guard<std::mutex> lk(layer_mutex_[l]);
                snap = layer_records_[l];
                l_ep = layer_decay_epoch_[size_t(l)];
            }
            const int limit = std::min(ne, static_cast<int>(snap.size()));

            uint64_t total_activations = 0ULL;
            int active_experts = 0;
            int specialist_count = 0;
            int generalist_count = 0;

            struct AnalyticsItem {
                int      expert;
                double   entropy;
                int      dom_id;
                bool     is_specialist;
                ExpertRecord rec;
            };
            std::vector<AnalyticsItem> items;
            items.reserve(size_t(limit));

            for (int e = 0; e < limit; ++e) {
                ExpertRecord r = snap[size_t(e)];
                r.ema_heat = effective_ema_heat(r, l_ep);
                total_activations += r.count;
                if (r.count == 0ULL && r.ema_heat <= 0.0f) {
                    continue;
                }
                ++active_experts;

                uint64_t dom_sum = 0ULL;
                int dom_id = 0;
                uint32_t dom_max = 0u;
                for (int d = 0; d < NUM_DOMAINS; ++d) {
                    dom_sum += r.domain_counts[d];
                    if (r.domain_counts[d] > dom_max) {
                        dom_max = r.domain_counts[d];
                        dom_id = d;
                    }
                }

                double norm_entropy = 1.0;
                if (dom_sum > 0ULL && log_num_domains > 0.0) {
                    double h = 0.0;
                    for (int d = 0; d < NUM_DOMAINS; ++d) {
                        if (r.domain_counts[d] > 0u) {
                            const double p = static_cast<double>(r.domain_counts[d]) / static_cast<double>(dom_sum);
                            h -= p * std::log(p);
                        }
                    }
                    norm_entropy = std::max(0.0, std::min(1.0, h / log_num_domains));
                }

                const bool spec = (norm_entropy < SPECIALIST_ENTROPY_THRESHOLD);
                if (spec) {
                    ++specialist_count;
                } else {
                    ++generalist_count;
                }
                items.push_back(AnalyticsItem{e, norm_entropy, dom_id, spec, r});
            }

            // Normalized HHI concentration score across layer's experts in [0, 1].
            double concentration = 0.0;
            if (total_activations > 0ULL) {
                double hhi = 0.0;
                const double inv_total = 1.0 / static_cast<double>(total_activations);
                for (const auto & it : items) {
                    const double share = static_cast<double>(it.rec.count) * inv_total;
                    hhi += share * share;
                }
                if (limit > 1) {
                    const double baseline = 1.0 / static_cast<double>(limit);
                    concentration = std::max(0.0, std::min(1.0, (hhi - baseline) / (1.0 - baseline)));
                } else {
                    concentration = 1.0;
                }
            }

            std::sort(items.begin(), items.end(), [](const AnalyticsItem & a, const AnalyticsItem & b) {
                if (a.rec.ema_heat != b.rec.ema_heat) return a.rec.ema_heat > b.rec.ema_heat;
                if (a.rec.count != b.rec.count) return a.rec.count > b.rec.count;
                return a.expert < b.expert;
            });

            if (top_k_per_layer >= 0 && static_cast<int>(items.size()) > top_k_per_layer) {
                items.resize(size_t(top_k_per_layer));
            }

            os << "    {\n"
               << "      \"layer\": " << l << ",\n"
               << "      \"concentration_score\": " << concentration << ",\n"
               << "      \"total_activations\": " << total_activations << ",\n"
               << "      \"active_experts\": " << active_experts << ",\n"
               << "      \"specialist_count\": " << specialist_count << ",\n"
               << "      \"generalist_count\": " << generalist_count << ",\n"
               << "      \"top_experts\": [";

            for (size_t i = 0; i < items.size(); ++i) {
                const auto & it = items[i];
                if (i == 0) os << "\n";
                os << "        {"
                   << "\"expert\": " << it.expert
                   << ", \"ema_heat\": " << it.rec.ema_heat
                   << ", \"count\": " << it.rec.count
                   << ", \"last_epoch\": " << it.rec.last_epoch
                   << ", \"entropy\": " << it.entropy
                   << ", \"role\": \"" << (it.is_specialist ? "specialist" : "generalist") << "\""
                   << ", \"dominant_domain_id\": " << it.dom_id
                   << ", \"dominant_domain\": \"" << domain_name(it.dom_id) << "\""
                   << ", \"domain_counts\": ["
                   << it.rec.domain_counts[0] << ", "
                   << it.rec.domain_counts[1] << ", "
                   << it.rec.domain_counts[2] << ", "
                   << it.rec.domain_counts[3] << "]"
                   << "}";
                if (i + 1 < items.size()) os << ",";
                os << "\n";
            }
            if (!items.empty()) {
                os << "      ";
            }
            os << "]\n    }";
            if (l + 1 < nl) os << ",";
            os << "\n";
        }

        os << "  ]\n}\n";
        return os.str();
    }

    bool export_json(const std::string & path, int top_k_per_layer = 16) const {
        if (path.empty()) {
            return false;
        }
        const std::string json = to_json_string(top_k_per_layer);
        return write_bytes_atomic(path, json.data(), json.size());
    }

private:
    static void atomic_max(std::atomic<int> & target, int val) noexcept {
        int cur = target.load(std::memory_order_relaxed);
        while (cur < val && !target.compare_exchange_weak(cur, val, std::memory_order_acq_rel)) {
        }
    }

    static void update_cooc_slot(ExpertRecord & prec, uint16_t dst_id) noexcept {
        int hit = -1;
        int empty = -1;
        int min_idx = 0;
        uint32_t min_cnt = UINT32_MAX;

        for (int j = 0; j < TOP_COOC; ++j) {
            const uint32_t c = prec.cooc_next_counts[j];
            if (c == 0u) {
                if (empty < 0) empty = j;
            } else {
                if (prec.cooc_next_ids[j] == dst_id) {
                    hit = j;
                    break;
                }
                if (c < min_cnt) {
                    min_cnt = c;
                    min_idx = j;
                }
            }
        }

        if (hit >= 0) {
            if (prec.cooc_next_counts[hit] == UINT32_MAX) {
                for (int j = 0; j < TOP_COOC; ++j) {
                    prec.cooc_next_counts[j] >>= 1;
                    if (prec.cooc_next_counts[j] == 0u) {
                        prec.cooc_next_ids[j] = 0xFFFFu;
                    }
                }
            }
            prec.cooc_next_counts[hit] += 1u;
        } else if (empty >= 0) {
            prec.cooc_next_ids[empty] = dst_id;
            prec.cooc_next_counts[empty] = 1u;
        } else {
            // Misra-Gries decay so a single noisy outlier never evicts steady co-activations.
            for (int j = 0; j < TOP_COOC; ++j) {
                if (prec.cooc_next_counts[j] > 0u) {
                    prec.cooc_next_counts[j] -= 1u;
                    if (prec.cooc_next_counts[j] == 0u) {
                        prec.cooc_next_ids[j] = 0xFFFFu;
                    }
                }
            }
            if (prec.cooc_next_counts[min_idx] == 0u) {
                prec.cooc_next_ids[min_idx] = dst_id;
                prec.cooc_next_counts[min_idx] = 1u;
            }
        }

        // Keep top-8 sorted descending by count for deterministic fast lookup.
        for (int i = 1; i < TOP_COOC; ++i) {
            const uint32_t kc = prec.cooc_next_counts[i];
            const uint16_t ki = prec.cooc_next_ids[i];
            int j = i - 1;
            while (j >= 0 && prec.cooc_next_counts[j] < kc) {
                prec.cooc_next_counts[j + 1] = prec.cooc_next_counts[j];
                prec.cooc_next_ids[j + 1]    = prec.cooc_next_ids[j];
                --j;
            }
            prec.cooc_next_counts[j + 1] = kc;
            prec.cooc_next_ids[j + 1]    = ki;
        }
    }

    void accumulate_1hop_locked(
            int layer,
            const int * src_ids,
            int n_src,
            const float * src_weights,
            int ne,
            std::vector<float> & dst_scores) const {
        std::lock_guard<std::mutex> lk(layer_mutex_[layer]);
        const auto & recs = layer_records_[layer];
        const int limit = std::min(ne, static_cast<int>(recs.size()));
        for (int i = 0; i < n_src; ++i) {
            const int se = src_ids[i];
            if (se < 0 || se >= limit) {
                continue;
            }
            const ExpertRecord & rec = recs[size_t(se)];
            uint64_t total_c = 0ULL;
            for (int j = 0; j < TOP_COOC; ++j) {
                total_c += rec.cooc_next_counts[j];
            }
            if (total_c == 0ULL) {
                continue;
            }
            const float w = (src_weights != nullptr) ? src_weights[i] : 1.0f;
            const double inv_total = 1.0 / static_cast<double>(total_c);
            for (int j = 0; j < TOP_COOC; ++j) {
                const uint32_t cnt = rec.cooc_next_counts[j];
                const uint16_t cid = rec.cooc_next_ids[j];
                if (cnt == 0u || cid >= static_cast<uint16_t>(ne)) {
                    continue;
                }
                dst_scores[size_t(cid)] += w * static_cast<float>(static_cast<double>(cnt) * inv_total);
            }
        }
    }

    static bool write_bytes_atomic(const std::string & path, const void * data, size_t nbytes) {
        const std::string tmp_path = path + ".tmp";
        std::FILE * fp = std::fopen(tmp_path.c_str(), "wb");
        if (!fp) {
            return false;
        }
        bool write_ok = true;
        if (nbytes > 0) {
            write_ok = (std::fwrite(data, 1, nbytes, fp) == nbytes);
        }
        const bool flush_ok = (std::fflush(fp) == 0);
        const bool close_ok = (std::fclose(fp) == 0);
        if (!write_ok || !flush_ok || !close_ok) {
            std::remove(tmp_path.c_str());
            return false;
        }
#if defined(_WIN32)
        if (!MoveFileExA(tmp_path.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
            std::remove(tmp_path.c_str());
            return false;
        }
        return true;
#else
        if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
            std::remove(tmp_path.c_str());
            return false;
        }
        return true;
#endif
    }

    static uint64_t fnv1a_64(const uint8_t * data, size_t len) noexcept {
        uint64_t h = FNV1A_OFFSET;
        for (size_t i = 0; i < len; ++i) {
            h ^= static_cast<uint64_t>(data[i]);
            h *= FNV1A_PRIME;
        }
        return h;
    }

    static void write_u16_le(uint8_t * p, uint16_t v) noexcept {
        p[0] = static_cast<uint8_t>(v & 0xFFu);
        p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    }

    static void write_u32_le(uint8_t * p, uint32_t v) noexcept {
        p[0] = static_cast<uint8_t>(v & 0xFFu);
        p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    }

    static void write_u64_le(uint8_t * p, uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) {
            p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
        }
    }

    static void write_f32_le(uint8_t * p, float v) noexcept {
        uint32_t u = 0u;
        std::memcpy(&u, &v, sizeof(u));
        write_u32_le(p, u);
    }

    static uint16_t read_u16_le(const uint8_t * p) noexcept {
        return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    }

    static uint32_t read_u32_le(const uint8_t * p) noexcept {
        return static_cast<uint32_t>(p[0]) |
               (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) |
               (static_cast<uint32_t>(p[3]) << 24);
    }

    static uint64_t read_u64_le(const uint8_t * p) noexcept {
        uint64_t v = 0ULL;
        for (int i = 0; i < 8; ++i) {
            v |= (static_cast<uint64_t>(p[i]) << (8 * i));
        }
        return v;
    }

    static float read_f32_le(const uint8_t * p) noexcept {
        const uint32_t u = read_u32_le(p);
        float v = 0.0f;
        std::memcpy(&v, &u, sizeof(v));
        return v;
    }

    static inline float effective_ema_heat(const ExpertRecord & rec, uint64_t layer_ep) noexcept {
        if (rec.ema_heat <= 0.0f) {
            return 0.0f;
        }
        const uint64_t delta = (layer_ep > rec.ema_epoch) ? (layer_ep - rec.ema_epoch) : 0ULL;
        if (delta == 0ULL) {
            return rec.ema_heat;
        }
        if (delta >= 4096ULL) {
            return 0.0f;
        }
        return rec.ema_heat * std::pow(EMA_DECAY, static_cast<float>(delta));
    }

    mutable std::array<std::mutex, MAX_LAYERS> layer_mutex_;
    std::array<std::vector<ExpertRecord>, MAX_LAYERS> layer_records_;
    std::array<uint64_t, MAX_LAYERS> layer_decay_epoch_{};

    mutable std::mutex step_mutex_;
    int  last_layer_seen_ = -1;
    bool step_primed_     = false;

    std::atomic<int>      n_layers_{0};
    std::atomic<int>      n_experts_{0};
    std::atomic<uint64_t> model_fingerprint_{0ULL};
    std::atomic<uint64_t> total_tokens_{0ULL};
    std::atomic<uint64_t> epoch_{0ULL};
};

} // namespace atlas
