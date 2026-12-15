import type { DayPlan } from "../types";

export type DayArt = "temple" | "sea" | "fort" | "nature" | "city";

const RULES: [DayArt, RegExp][] = [
  ["fort", /\b(fort|palace|mahal|qila|durg|haveli)\b/],
  ["temple", /\b(temple|mandir|deul|shrine|church|mosque|masjid|monastery|gurudwara|stupa|ghat)\b/],
  ["sea", /\b(beach|sea|coast|backwater|houseboat|lake|boat|island|cruise|bay|lagoon|shore)\b/],
  ["nature", /\b(trek|hill|hike|park|wildlife|forest|tea|waterfall|valley|safari|garden|desert|dunes?|sanctuary)\b/],
];

/** The illustration for a day card, picked from the day's title and items. */
export function dayArt(day: DayPlan): DayArt {
  const text = [day.title, ...day.items.map((i) => i.title)].join(" ").toLowerCase();
  let best: DayArt = "city";
  let bestCount = 0;
  for (const [art, re] of RULES) {
    const count = text.match(new RegExp(re.source, "g"))?.length ?? 0;
    if (count > bestCount) {
      best = art;
      bestCount = count;
    }
  }
  return best;
}

/** First temperature in a weather fact, e.g. "Puri 27°C, clear" -> "27°". */
export function temperature(text: string): string | null {
  const m = text.match(/(-?\d+(?:\.\d+)?)\s*°\s*C/i);
  return m ? `${Math.round(Number(m[1]))}°` : null;
}
