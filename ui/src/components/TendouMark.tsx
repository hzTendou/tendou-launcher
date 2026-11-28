import React from 'react';

interface TendouMarkProps {
  className?: string;
  decorative?: boolean;
}

/**
 * Tendou Launcher official mascot icon.
 */
export const TendouMark: React.FC<TendouMarkProps> = React.memo(
  ({ className = 'w-6 h-6', decorative = false }) => (
    <img
      src="/icon.png"
      alt={decorative ? '' : 'Tendou'}
      aria-hidden={decorative || undefined}
      decoding="async"
      draggable={false}
      className={`object-contain select-none ${className}`}
    />
  ),
);
TendouMark.displayName = 'TendouMark';
