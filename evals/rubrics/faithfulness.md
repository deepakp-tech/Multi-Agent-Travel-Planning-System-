# Faithfulness (claim level)

Extract the **checkable factual claims** in the plan: prices and fares, named hotels, flights
and airlines, opening hours, travel times and durations, weather figures and forecasts, entry
fees, distances. Do not extract opinions, generic advice, the user's own constraints, or the
plan's structure ("Day 2 in Puri").

For each claim decide, using **only** the numbered facts (F1, F2, ...) provided:
- **supported**: a fact states it (same figure, name or time; rounding is fine).
- **unsupported**: no fact states it, or a fact contradicts it.
- **estimate**: the plan itself labels it an estimate ("estimate", "approx.", "~") — these are
  excluded from the score.

Score = supported / (supported + unsupported), computed by code. With no checkable claims the
score is not applicable.

For comparison with human ratings on a 1-5 scale, the ratio maps to:
- **5**: >= 0.95 — every checkable claim is backed by a fact.
- **4**: >= 0.85
- **3**: >= 0.70 — most claims are backed; a few named places, prices or times have no source.
- **2**: >= 0.50
- **1**: < 0.50 — many specific claims are not in the facts (invented hotels, prices or flights).
