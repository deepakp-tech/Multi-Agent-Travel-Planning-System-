/** Sahayatri mark: a marigold sun with a peacock-feather eye and a flight arc. */
export function Logo({ size = 32 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 40 40" aria-hidden="true" focusable="false">
      <circle cx="20" cy="20" r="19" fill="#F2A23A" />
      <ellipse cx="20" cy="22" rx="9" ry="11" fill="#0B5563" />
      <ellipse cx="20" cy="23" rx="5" ry="6.5" fill="#1F8A5B" />
      <circle cx="20" cy="24" r="2.6" fill="#0B3C46" />
      <path d="M6 14 C 14 4, 28 4, 35 12" fill="none" stroke="#0B3C46" strokeWidth="2" strokeDasharray="1.5 3" strokeLinecap="round" />
    </svg>
  );
}
