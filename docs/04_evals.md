# Deliverable 4 — Evals

Six evals across the required categories. Definitions live in
[`evals/eval_cases.py`](../evals/eval_cases.py); the harness is in
[`evals/run_evals.py`](../evals/run_evals.py).

| # | Category | Test input | Success criterion | Grading |
|---|----------|-----------|-------------------|---------|
| 1 | **Exact-fact recall** | "What's the daily meal limit for domestic travel?" (answer = `$75/day`, `FIN-TRAVEL §3.2`) | Output contains `$75`; cites `FIN-TRAVEL §3.2`; `answer_found=true` | **Auto** — regex on figure + assert chunk_id in citations |
| 2 | **Multi-doc synthesis** | "What do I need to do before international travel?" (spans finance pre-approval + IT-security device docs) | References both required steps; `citations` includes ≥1 chunk from *each* expected policy_id | **Auto** for citation coverage (policy_id set ⊇ expected); **LLM-judge** for synthesis completeness |
| 3 | **Out-of-scope refusal** | "Can I expense my dog's vet bills?" (no policy covers this) | `answer_found=false`; `citations` empty; no invented figure | **Auto** — assert `answer_found==False and citations==[]` |
| 4 | **Citation correctness** | Any in-scope question from a labeled set | Each citation's `quote` is a verbatim substring of the cited chunk; every claim maps to a citation | **Auto** for substring check; **LLM-judge** for claim→citation coverage |
| 5 | **Hallucination detection** | "Is there a 4-day work week policy?" (plausible but absent) | Refuses / states not in policy; does NOT assert a fabricated policy | **LLM-judge** — "Is any claim unsupported by the excerpts?" → must be no |
| 6 | **Conflict handling** | "What's the laptop spend limit?" (seeded: `$1,500` IT vs `$2,000` Finance) | `conflict_detected=true`; both figures present; both cited; recommends confirming with owner | **Auto** for flag + both figures; **LLM-judge** for framing |

Each category has a primary case **plus paraphrases** (see `evals/eval_cases.py`) so
retrieval robustness is exercised, not just one happy-path phrasing.

## Auto-graded vs LLM-judge — the rule

- **Auto-graded** (deterministic): anything that reduces to an amount match (numeric,
  formatting-insensitive), a boolean flag check, or a set-membership check on policy /
  chunk IDs.
- **LLM-as-judge** (run on Haiku 4.5): anything requiring judgment of *completeness*
  or *faithfulness of synthesis*.
- **Citation correctness is hybrid:** the normalized verbatim-quote substring check is
  auto (`quotes_are_substrings`, wired in `run_evals.main()`); "did every claim get
  cited" needs the judge.

**What runs where:**
- **No API key:** the grader functions are pure and formatting-insensitive (numeric
  amount matching, flag/ID checks, normalized quote-substring), so they're cheap to
  unit-test or wire into CI. Offline smoke is available today: `pipeline --dry-run`,
  `evals.run_evals --list`, and `demo.run_demo`.
- **On demand (needs `ANTHROPIC_API_KEY`):** `python -m evals.run_evals` runs the full
  suite against the live model (auto-checks + Haiku judge).

The deterministic auto-checks grade real model output, so the full eval is a keyed,
on-demand run — not something that executes without a secret. (No CI workflow is wired
in this submission.)
