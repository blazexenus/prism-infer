/** Pure monochrome geometric prism vector emblem inheriting `currentColor`. */
export function PrismLogo({ className = "h-5 w-5" }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.75"
      strokeLinecap="square"
      strokeLinejoin="miter"
      className={className}
      aria-hidden="true"
    >
      <polygon points="12,3 21,19 3,19" />
      <line x1="12" y1="3" x2="12" y2="19" />
      <line x1="7.5" y1="11" x2="16.5" y2="11" />
    </svg>
  );
}
