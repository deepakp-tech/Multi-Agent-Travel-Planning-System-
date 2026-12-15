import type { DayArt as Art } from "../../utils/dayArt";

/** Small decorative illustration for a day card (white + marigold on the coloured panel). */
export function DayArt({ art }: { art: Art }) {
  const common = { width: 76, height: 56, viewBox: "0 0 76 56", "aria-hidden": true, focusable: false } as const;
  switch (art) {
    case "temple":
      return (
        <svg {...common}>
          <path d="M20 52 V30 C20 18 26 10 32 6 C38 10 44 18 44 30 V52 Z" fill="#fff" opacity="0.92" />
          <circle cx="32" cy="5" r="3" fill="#F2A23A" />
          <path d="M48 52 V38 C48 32 51 28 55 25 C59 28 62 32 62 38 V52 Z" fill="#fff" opacity="0.7" />
          <rect x="12" y="50" width="56" height="4" rx="1" fill="#F2A23A" />
        </svg>
      );
    case "sea":
      return (
        <svg {...common}>
          <circle cx="56" cy="14" r="8" fill="#F2A23A" />
          <path d="M24 34 V14 L40 34 Z" fill="#fff" />
          <path d="M14 36 H46 L40 42 H20 Z" fill="#F2A23A" />
          <path d="M2 46 C10 42 16 50 24 46 S38 42 46 46 S60 50 74 45" fill="none" stroke="#fff" strokeWidth="3" strokeLinecap="round" />
          <path d="M2 53 C10 49 16 57 24 53 S38 49 46 53 S60 57 74 52" fill="none" stroke="#fff" strokeWidth="2" strokeLinecap="round" opacity="0.6" />
        </svg>
      );
    case "fort":
      return (
        <svg {...common}>
          <path d="M8 52 V22 H14 V16 H20 V22 H26 V16 H32 V22 H38 V12 H50 V22 H56 V16 H62 V22 H68 V52 Z" fill="#fff" opacity="0.92" />
          <path d="M34 52 V40 C34 36 37 33 40 33 C43 33 46 36 46 40 V52 Z" fill="#F2A23A" />
          <path d="M44 12 V4 L52 7 L44 10" fill="#F2A23A" />
        </svg>
      );
    case "nature":
      return (
        <svg {...common}>
          <circle cx="58" cy="12" r="7" fill="#F2A23A" />
          <path d="M0 52 L22 22 L36 40 L48 28 L76 52 Z" fill="#fff" opacity="0.9" />
          <path d="M18 52 V44 M14 46 L18 38 L22 46 Z" stroke="#F2A23A" strokeWidth="2" fill="#F2A23A" />
        </svg>
      );
    default:
      return (
        <svg {...common}>
          <rect x="8" y="24" width="14" height="28" fill="#fff" opacity="0.75" />
          <rect x="24" y="12" width="16" height="40" fill="#fff" opacity="0.95" />
          <rect x="42" y="20" width="12" height="32" fill="#fff" opacity="0.8" />
          <rect x="56" y="30" width="12" height="22" fill="#fff" opacity="0.65" />
          <rect x="28" y="18" width="3" height="3" fill="#F2A23A" />
          <rect x="34" y="26" width="3" height="3" fill="#F2A23A" />
          <rect x="4" y="51" width="68" height="3" fill="#F2A23A" />
        </svg>
      );
  }
}
