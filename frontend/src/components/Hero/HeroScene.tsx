import { useReducedMotion } from "../../hooks/useReducedMotion";

// Illustrated band at the bottom of the hero: sun, layered hills, temple spires, palm,
// sea waves, a sailboat and a dotted flight path with a plane. Decorative (aria-hidden).
const FLIGHT = "M 60 150 C 300 40, 620 30, 860 90 S 1250 120, 1390 40";

export function HeroScene() {
  const still = useReducedMotion();
  return (
    <svg
      viewBox="0 0 1440 220"
      preserveAspectRatio="xMidYMax slice"
      aria-hidden="true"
      focusable="false"
      style={{ display: "block", width: "100%", height: "100%" }}
    >
      <circle cx="1180" cy="92" r="46" fill="#F2A23A" opacity="0.9" />
      <circle cx="1180" cy="92" r="64" fill="#F2A23A" opacity="0.14" />
      <path d={FLIGHT} fill="none" stroke="#FFFFFF" strokeOpacity="0.55" strokeWidth="2" strokeDasharray="2 9" strokeLinecap="round" />
      <g>
        {/* plane, drawn pointing right; animateMotion rotates it along the path */}
        <path d="M -12 -2 L 6 -2 L 12 0 L 6 2 L -12 2 Z M -4 -2 L -10 -10 L -6 -10 L 4 -2 Z M -4 2 L -10 10 L -6 10 L 4 2 Z M -12 -2 L -15 -6 L -12 -6 L -9 -2 Z" fill="#FFFFFF" />
        {still ? (
          <animateMotion dur="1s" path={FLIGHT} rotate="auto" keyPoints="0.62;0.62" keyTimes="0;1" calcMode="linear" fill="freeze" />
        ) : (
          <animateMotion dur="18s" repeatCount="indefinite" path={FLIGHT} rotate="auto" />
        )}
      </g>
      <path d="M0 150 C 180 110 300 120 470 140 C 650 160 760 110 960 118 C 1150 126 1300 100 1440 118 V220 H0 Z" fill="#1B6B79" opacity="0.65" />
      <path d="M0 172 C 220 140 380 150 560 166 C 760 184 900 150 1100 156 C 1260 160 1360 150 1440 156 V220 H0 Z" fill="#0E5F6D" />
      {/* temple spires (rekha deul silhouettes) */}
      <g fill="#0B3C46">
        <path d="M168 176 V128 C168 104 178 84 190 74 C202 84 212 104 212 128 V176 Z" />
        <rect x="185" y="62" width="10" height="12" rx="2" />
        <circle cx="190" cy="58" r="5" fill="#F2A23A" />
        <path d="M222 176 V146 C222 132 228 122 236 116 C244 122 250 132 250 146 V176 Z" />
        <rect x="232" y="108" width="8" height="9" rx="2" />
        <path d="M140 176 V156 C140 148 145 142 150 139 C155 142 160 148 160 156 V176 Z" />
        <rect x="128" y="170" width="140" height="8" />
      </g>
      {/* palm */}
      <g fill="#0B3C46">
        <path d="M352 180 C 350 150 356 128 366 108 L 370 110 C 362 130 358 152 360 180 Z" />
        <path d="M368 108 C 350 96 332 98 318 108 C 336 100 352 104 366 112 Z" />
        <path d="M368 108 C 386 94 404 96 418 106 C 400 100 384 104 370 112 Z" />
        <path d="M368 108 C 362 88 346 80 332 82 C 348 88 358 96 366 110 Z" />
        <path d="M368 108 C 378 88 394 82 408 84 C 392 90 380 98 370 110 Z" />
      </g>
      {/* sea */}
      <path d="M0 188 C 60 180 120 196 180 188 S 300 180 360 188 S 480 196 540 188 S 660 180 720 188 S 840 196 900 188 S 1020 180 1080 188 S 1200 196 1260 188 S 1380 180 1440 188 V220 H0 Z" fill="#0B3C46" />
      <path d="M0 200 C 60 194 120 206 180 200 S 300 194 360 200 S 480 206 540 200 S 660 194 720 200 S 840 206 900 200 S 1020 194 1080 200 S 1200 206 1260 200 S 1380 194 1440 200" fill="none" stroke="#FFFFFF" strokeOpacity="0.25" strokeWidth="2" />
      {/* sailboat */}
      <g transform="translate(980 160)">
        <path d="M0 22 H44 L36 30 H8 Z" fill="#F2A23A" />
        <path d="M22 0 V22 H4 Z" fill="#FFFFFF" />
        <path d="M24 4 V22 H38 Z" fill="#FFFFFF" opacity="0.8" />
      </g>
    </svg>
  );
}
