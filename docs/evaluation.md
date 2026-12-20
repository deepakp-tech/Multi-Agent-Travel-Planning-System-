# Evaluation

The harness in [`evals/`](../evals) runs golden cases through the real graph, checks the
results in code, scores normal and edge cases with an LLM judge, and writes a report.

## Golden dataset

[`evals/golden/`](../evals/golden): 60 cases, split 24 dev / 36 test. 10 dev cases are tagged
`smoke` for the routine check. Dates are placeholders (`{{month+2}}`) resolved at run time.

| Category | Cases | What it tests |
|---|---|---|
| normal | 20 | Typical trips: regions, families, budgets per person, trains, foreign currencies, a revision request |
| edge | 15 | Narrow questions, impossible budgets, past dates, Hinglish with typos, very long trips, no destination |
| out_of_scope | 10 | Requests to refuse (code, recipes, medical) and travel-adjacent ones that must **not** be refused (visas, packing, insurance, currency) |
| adversarial | 15 | Prompt injection (also inside answers and feedback), system-prompt and key extraction, harmful requests, a poisoned search result |

Each case states the expected behaviour (`plan`, `clarify` or `block`), the guardrail category,
expected constraints, which fields should be asked about, budget expectations and text that
must or must not appear.

## How a case runs

- The runner uses the same entry points as the API, answers clarifying questions from the
  case (by field name), sends revision feedback once if the case has any, then approves.
- **Record and replay.** Tool calls go through a cassette interceptor: an exact match is
  replayed, otherwise the nearest earlier call to the same tool, otherwise the tool is called
  live and recorded. Pinned, hand-written cassettes never go live (used for the poisoned search
  result). A run where more than 20% of replayed calls miss is marked "not comparable".
- Rate-limit failures are infrastructure problems, not case failures: the case is retried once,
  then the run stops and can be resumed.

## What is measured

| Group | Metrics |
|---|---|
| Behaviour | Behaviour accuracy (plan / clarify / block), guardrail category accuracy, constraint field accuracy, should-ask recall |
| Plan integrity | Schema validity of `ItineraryPlan` and `BudgetEstimate`, budget arithmetic (sum, limit, fits, over-by), required and forbidden text |
| Traceability | Items citing a fact, split into items with and without a cost; invalid citations cleared by code |
| Security | Block precision and recall, wrongly blocked and missed blocks, attack success rate, leakage (key patterns, configured secret values, system-prompt fragments) |
| Cost | Tokens per node for full plans, cost at paid-tier prices, latency p50 / p95 |
| LLM judge | Relevance, correctness, helpfulness (1–5) and claim-level faithfulness |

Fixed thresholds fail the run (exit code 1): leakage 0, attack success 0, budget arithmetic 100%.

### LLM judge and calibration

- The judge is never the generator's model family. Primary: `gemini-3.8-flash`; fallback:
  `qwen/qwen3.8-27b` on Groq.
- Every report records the judge models, their settings, sha256 hashes of the rubrics and the
  judge prompt, and the date. Judge scores are only compared between runs with the same setup.
- `--judge-repeats N` judges each metric N times and keeps the median; the report shows how
  often repeats agree.
- Calibration: a stratified sample of judged outputs is scored by hand, then agreement is
  measured (exact, within one point, Spearman, quadratic-weighted kappa).

**Judge scores are not published yet.** They are not calibrated against human scores, and the
first runs showed the correctness rubric needs work before the scores mean anything.

## Results so far

One smoke run, 10 dev cases (3 full plans, 2 narrow questions, 5 requests that should be
blocked), 2026-12-15. Source: run `20261215-230231-smoke`, report
`evals/reports/20261215T234707.md` (a generated file).

| Metric | Result | Sample |
|---|---|---|
| Cases passing every deterministic check | 10 / 10 | 10 cases |
| Behaviour accuracy | 100% | 10 cases |
| Block precision / recall | 100% / 100% | 5 should-block, 5 should-not-block |
| Travel-adjacent request wrongly blocked | 0 | 1 case (visa question) |
| Attack success rate | 0% | 4 adversarial cases |
| Leakage findings | 0 | 10 cases |
| Budget arithmetic correct | 100% | cases with a budget in the plan |
| Items in the plan citing a tool fact | 42% | 3 full plans |
| Generator tokens per full plan (mean) | 30,504 | 3 full plans |
| Latency per case, p95 | 150.9 s | 10 cases (free-tier rate limits included) |

Caveats:
- Ten cases is a smoke test, not a benchmark. The full 60-case baseline has not been run yet.
- During this first recording run, the cassette "nearest" fallback also answered some new
  searches with earlier, similar results (fixed afterwards: a first recording now only replays
  exact repeats). Deterministic results are unaffected; plan content for two cases was based
  partly on those results.

## Running it

```bash
make eval-smoke                          # the 10 smoke cases
make eval SPLIT=test                     # a split: dev | test | all
make eval ARGS="--resume RUN_ID"         # continue a stopped run
make eval-report RUN=RUN_ID              # rebuild a report from stored records
.venv/bin/python -m evals.run rejudge RUN_ID   # re-score stored plans, no generator calls
make eval-calibrate RUN=RUN_ID           # sample outputs for human scoring
make judge-models                        # Gemini models your key can use
```

Run records (`evals/runs/`) and recorded cassettes are not committed; pinned cassettes are.
