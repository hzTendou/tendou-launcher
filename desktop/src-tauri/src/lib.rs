use std::io::Write;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Manager, RunEvent, WindowEvent};

const DEFAULT_PORT: u16 = 8000;
static SHUTTING_DOWN: AtomicBool = AtomicBool::new(false);

fn log_desktop_error(msg: &str) {
    eprintln!("{}", msg);
    let log_path = std::env::temp_dir().join("tendou-studio.log");
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
    {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let _ = writeln!(file, "[{}] {}", ts, msg);
    }
}

#[cfg(windows)]
struct WinJobGuard {
    handle: windows_sys::Win32::Foundation::HANDLE,
}

#[cfg(windows)]
unsafe impl Send for WinJobGuard {}

#[cfg(windows)]
impl Drop for WinJobGuard {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                windows_sys::Win32::Foundation::CloseHandle(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

struct ManagedBackend {
    child: Option<Child>,
    port: u16,
    base_url: String,
    api_v1_url: String,
    #[cfg(windows)]
    _win_job: Option<WinJobGuard>,
}

struct BackendState(Mutex<ManagedBackend>);

#[tauri::command]
fn get_backend_url(state: tauri::State<'_, BackendState>) -> String {
    state
        .0
        .lock()
        .map(|g| g.base_url.clone())
        .unwrap_or_else(|_| format!("http://127.0.0.1:{}", DEFAULT_PORT))
}

fn resolve_preferred_port() -> u16 {
    std::env::var("TENDOU_PORT")
        .ok()
        .and_then(|v| v.trim().parse::<u16>().ok())
        .filter(|&p| p > 0)
        .unwrap_or(DEFAULT_PORT)
}

fn allocate_backend_port(preferred: u16) -> u16 {
    if let Ok(listener) = TcpListener::bind(("127.0.0.1", preferred)) {
        drop(listener);
        return preferred;
    }
    if let Ok(listener) = TcpListener::bind(("127.0.0.1", 0)) {
        if let Ok(addr) = listener.local_addr() {
            let port = addr.port();
            drop(listener);
            return port;
        }
    }
    preferred
}

fn is_server_healthy(base_url: &str) -> bool {
    let client = match reqwest::blocking::Client::builder()
        .timeout(Duration::from_millis(800))
        .build()
    {
        Ok(c) => c,
        Err(_) => return false,
    };
    client
        .get(format!("{}/health", base_url))
        .send()
        .map(|r| r.status().is_success())
        .unwrap_or(false)
}

fn find_project_root() -> Option<PathBuf> {
    if let Ok(env_root) = std::env::var("TENDOU_ROOT") {
        let p = PathBuf::from(env_root);
        if p.join("atlas_server.py").is_file() {
            return Some(p);
        }
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            candidates.push(parent.to_path_buf());
            candidates.push(parent.join("resources"));
            if let Some(grandparent) = parent.parent() {
                candidates.push(grandparent.join("share").join("tendou-launcher"));
                candidates.push(grandparent.join("lib").join("tendou-studio"));
            }
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(home) = std::env::var("HOME") {
            candidates.push(PathBuf::from(&home).join(".local/share/tendou-launcher"));
            candidates.push(PathBuf::from(&home).join("tendou-launcher"));
        }
        candidates.push(PathBuf::from("/opt/tendou-launcher"));
    }
    #[cfg(windows)]
    {
        if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
            candidates.push(PathBuf::from(local_app).join("TendouLauncher"));
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    candidates.push(manifest_dir);

    for start in candidates {
        let mut cur: Option<&Path> = Some(start.as_path());
        while let Some(dir) = cur {
            if dir.join("atlas_server.py").is_file() {
                return Some(dir.to_path_buf());
            }
            cur = dir.parent();
        }
    }
    None
}

fn is_runnable_python(path: &Path) -> bool {
    let mut cmd = Command::new(path);
    cmd.arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd.status().map(|s| s.success()).unwrap_or(false)
}

fn resolve_python_executable(root: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        let venv_audit = root.join(".venv-audit").join("Scripts").join("python.exe");
        if venv_audit.is_file() && is_runnable_python(&venv_audit) {
            return venv_audit;
        }
        let venv = root.join(".venv").join("Scripts").join("python.exe");
        if venv.is_file() && is_runnable_python(&venv) {
            return venv;
        }
        PathBuf::from("python.exe")
    }
    #[cfg(not(windows))]
    {
        let venv_audit = root.join(".venv-audit").join("bin").join("python");
        if venv_audit.is_file() && is_runnable_python(&venv_audit) {
            return venv_audit;
        }
        let venv = root.join(".venv").join("bin").join("python");
        if venv.is_file() && is_runnable_python(&venv) {
            return venv;
        }
        PathBuf::from("python3")
    }
}

#[cfg(windows)]
fn attach_child_to_kill_on_close_job(child: &Child) -> Option<WinJobGuard> {
    use std::mem::size_of;
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    unsafe {
        let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if job.is_null() {
            return None;
        }
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        let ok_set = SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &info as *const _ as *const std::ffi::c_void,
            size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        );
        if ok_set == 0 {
            windows_sys::Win32::Foundation::CloseHandle(job);
            return None;
        }
        let proc_handle = child.as_raw_handle() as windows_sys::Win32::Foundation::HANDLE;
        if AssignProcessToJobObject(job, proc_handle) == 0 {
            windows_sys::Win32::Foundation::CloseHandle(job);
            return None;
        }
        Some(WinJobGuard { handle: job })
    }
}

fn spawn_backend_if_needed() -> ManagedBackend {
    let preferred_port = resolve_preferred_port();
    let preferred_base = format!("http://127.0.0.1:{}", preferred_port);
    if is_server_healthy(&preferred_base) {
        return ManagedBackend {
            child: None,
            port: preferred_port,
            api_v1_url: format!("{}/v1", preferred_base),
            base_url: preferred_base,
            #[cfg(windows)]
            _win_job: None,
        };
    }

    let Some(root) = find_project_root() else {
        log_desktop_error("[Tendou Studio] Could not locate atlas_server.py; waiting for external server.");
        return ManagedBackend {
            child: None,
            port: preferred_port,
            api_v1_url: format!("{}/v1", preferred_base),
            base_url: preferred_base,
            #[cfg(windows)]
            _win_job: None,
        };
    };

    let port = allocate_backend_port(preferred_port);
    let base_url = format!("http://127.0.0.1:{}", port);
    let api_v1_url = format!("{}/v1", base_url);

    let py = resolve_python_executable(&root);
    let server_script = root.join("atlas_server.py");

    let mut cmd = Command::new(&py);
    cmd.current_dir(&root)
        .env_remove("__EGL_VENDOR_LIBRARY_FILENAMES")
        .env_remove("WEBKIT_DISABLE_DMABUF_RENDERER")
        .arg(&server_script)
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string())
        .arg("--no-auto-start-engine")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        #[cfg(target_os = "linux")]
        let parent_pid = unsafe { libc::getpid() };
        cmd.process_group(0);
        #[cfg(target_os = "linux")]
        unsafe {
            cmd.pre_exec(move || {
                if libc::prctl(
                    libc::PR_SET_PDEATHSIG,
                    libc::SIGTERM as libc::c_ulong,
                    0 as libc::c_ulong,
                    0 as libc::c_ulong,
                    0 as libc::c_ulong,
                ) != 0
                {
                    return Err(std::io::Error::last_os_error());
                }
                if libc::getppid() != parent_pid {
                    libc::raise(libc::SIGTERM);
                }
                Ok(())
            });
        }
    }

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
        let mut dll_dirs: Vec<PathBuf> = [
            root.join("releases").join("tendou-v0.19.0-stable").join("bin"),
            root.join("releases").join("tendou-v0.18.0-stable").join("bin"),
            root.join("releases").join("tendou-v0.17.1-stable").join("bin"),
            root.join("llama.cpp").join("build").join("bin").join("Release"),
            root.join(".cuda-win").join("toolkit").join("bin"),
        ]
        .into_iter()
        .filter(|p| p.is_dir())
        .collect();
        if !dll_dirs.is_empty() {
            if let Some(existing_path) = std::env::var_os("PATH") {
                dll_dirs.extend(std::env::split_paths(&existing_path));
            }
            if let Ok(joined) = std::env::join_paths(dll_dirs) {
                cmd.env("PATH", joined);
            }
        }
    }

    match cmd.spawn() {
        Ok(child) => {
            #[cfg(windows)]
            let win_job = attach_child_to_kill_on_close_job(&child);
            // Wait briefly (up to ~2.5s) for FastAPI /health so WebView opens connected without an initial error flash
            for _ in 0..17 {
                if is_server_healthy(&base_url) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(150));
            }
            ManagedBackend {
                child: Some(child),
                port,
                base_url,
                api_v1_url,
                #[cfg(windows)]
                _win_job: win_job,
            }
        }
        Err(err) => {
            log_desktop_error(&format!(
                "[Tendou Studio] Failed to spawn backend via {:?} on port {}: {}",
                py, port, err
            ));
            ManagedBackend {
                child: None,
                port,
                base_url,
                api_v1_url,
                #[cfg(windows)]
                _win_job: None,
            }
        }
    }
}

fn shutdown_managed_backend(app: &AppHandle) {
    if let Some(state) = app.try_state::<BackendState>() {
        let (base_url, child_opt) = match state.0.lock() {
            Ok(mut guard) => {
                #[cfg(windows)]
                {
                    // Take child first; WinJobGuard drops after grace period below
                }
                (guard.base_url.clone(), guard.child.take())
            }
            Err(_) => return,
        };

        if let Some(mut child) = child_opt {
            // Request graceful VRAM release via Studio API first
            if let Ok(client) = reqwest::blocking::Client::builder()
                .timeout(Duration::from_secs(4))
                .build()
            {
                let _ = client
                    .post(format!("{}/api/ui/engine/stop", base_url))
                    .send();
            }

            #[cfg(unix)]
            {
                let pid = child.id() as libc::pid_t;
                unsafe {
                    libc::kill(-pid, libc::SIGTERM);
                }
                let mut exited = false;
                for _ in 0..90 {
                    if matches!(child.try_wait(), Ok(Some(_))) {
                        exited = true;
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
                if !exited {
                    unsafe {
                        libc::kill(-pid, libc::SIGKILL);
                    }
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }

            #[cfg(windows)]
            {
                let mut exited = false;
                for _ in 0..20 {
                    if matches!(child.try_wait(), Ok(Some(_))) {
                        exited = true;
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
                if !exited {
                    let _ = child.kill();
                    let _ = child.wait();
                }
                if let Ok(mut guard) = state.0.lock() {
                    guard._win_job = None;
                }
            }
        }
    }
}

fn initiate_graceful_exit(app: &AppHandle) {
    if SHUTTING_DOWN.swap(true, Ordering::SeqCst) {
        return;
    }
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.eval("window.dispatchEvent(new CustomEvent('tendou-app-closing'));");
        let _ = win.hide();
    }
    let app_handle = app.clone();
    std::thread::spawn(move || {
        shutdown_managed_backend(&app_handle);
        app_handle.exit(0);
    });
}

fn copy_text_to_clipboard(text: &str) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        if let Ok(mut proc) = Command::new("cmd")
            .args(["/C", "clip"])
            .creation_flags(CREATE_NO_WINDOW)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            if let Some(mut stdin) = proc.stdin.take() {
                let _ = stdin.write_all(text.as_bytes());
            }
            let _ = proc.wait();
        }
    }
    #[cfg(not(windows))]
    {
        for (bin, args) in [
            ("wl-copy", &[][..]),
            ("xclip", &["-selection", "clipboard"][..]),
            ("xsel", &["--clipboard", "--input"][..]),
        ] {
            if let Ok(mut proc) = Command::new(bin)
                .args(args)
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
            {
                if let Some(mut stdin) = proc.stdin.take() {
                    let _ = stdin.write_all(text.as_bytes());
                }
                if proc.wait().map(|s| s.success()).unwrap_or(false) {
                    return;
                }
            }
        }
    }
}

fn show_main_window(app: &AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.unminimize();
        let _ = win.show();
        let _ = win.set_focus();
    }
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let managed = spawn_backend_if_needed();
    let backend_port = managed.port;
    let backend_base_url = managed.base_url.clone();
    let backend_api_v1_url = managed.api_v1_url.clone();
    let base_url_json =
        serde_json::to_string(&backend_base_url).unwrap_or_else(|_| "\"http://127.0.0.1:8000\"".to_string());
    let init_script = format!(
        "if (window.__TENDOU_API_BASE__ !== {0}) {{ window.__TENDOU_API_BASE__ = {0}; window.dispatchEvent(new CustomEvent('tendou-api-base', {{ detail: {0} }})); }}",
        base_url_json
    );
    let page_load_script = init_script.clone();
    let setup_base_url = backend_base_url.clone();
    let setup_api_v1_url = backend_api_v1_url.clone();
    let setup_init_script = init_script;

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_opener::init())
        .manage(BackendState(Mutex::new(managed)))
        .invoke_handler(tauri::generate_handler![get_backend_url])
        .on_page_load(move |webview, _payload| {
            let _ = webview.eval(page_load_script.as_str());
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                if !SHUTTING_DOWN.load(Ordering::SeqCst) {
                    api.prevent_close();
                    initiate_graceful_exit(window.app_handle());
                }
            }
        })
        .setup(move |app| {
            let open_item = MenuItem::with_id(app, "open", "Open Tendou Studio", true, None::<&str>)?;
            let restart_item = MenuItem::with_id(app, "restart", "Restart Engine", true, None::<&str>)?;
            let copy_item = MenuItem::with_id(
                app,
                "copy_url",
                format!("Copy API URL ({})", setup_api_v1_url),
                true,
                None::<&str>,
            )?;
            let sep = PredefinedMenuItem::separator(app)?;
            let quit_item = MenuItem::with_id(app, "quit", "Quit & Stop Engine", true, None::<&str>)?;

            let tray_menu = Menu::with_items(app, &[&open_item, &restart_item, &copy_item, &sep, &quit_item])?;

            let restart_base_url = setup_base_url.clone();
            let copy_api_url = setup_api_v1_url.clone();
            let mut tray_builder = TrayIconBuilder::new()
                .menu(&tray_menu)
                .tooltip(format!(
                    "Tendou Studio v0.19.0 — Hybrid MoE Inference Engine (127.0.0.1:{})",
                    backend_port
                ))
                .on_menu_event(move |app, event| match event.id.as_ref() {
                    "open" => show_main_window(app),
                    "restart" => {
                        let url = format!("{}/api/ui/engine/restart", restart_base_url);
                        std::thread::spawn(move || {
                            if let Ok(client) = reqwest::blocking::Client::builder()
                                .timeout(Duration::from_secs(30))
                                .build()
                            {
                                let _ = client
                                    .post(url)
                                    .header("Content-Type", "application/json")
                                    .body("{}")
                                    .send();
                            }
                        });
                    }
                    "copy_url" => copy_text_to_clipboard(&copy_api_url),
                    "quit" => {
                        initiate_graceful_exit(app);
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        show_main_window(tray.app_handle());
                    }
                });

            if let Some(win) = app.get_webview_window("main") {
                let _ = win.eval(setup_init_script.as_str());
                if let Some(icon) = app.default_window_icon() {
                    let _ = win.set_icon(icon.clone());
                }
            }
            if let Some(icon) = app.default_window_icon() {
                tray_builder = tray_builder.icon(icon.clone());
            }
            let _ = tray_builder.build(app)?;

            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building Tendou Studio Tauri application");

    app.run(|app_handle, event| {
        if let RunEvent::Exit = event {
            shutdown_managed_backend(app_handle);
        }
    });
}
