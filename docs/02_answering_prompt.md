# Deliverable 2 — Answering Prompt

## Output format choice: JSON (not Markdown)

Citations must be **machine-extractable** so the UI can render clickable source
links and so evals can auto-grade citation correctness against retrieved chunk IDs.
A Markdown blob makes both fragile. The model returns JSON; the UI renders the
`answer_markdown` field for humans, and the `citations` array drives the source panel.

Enforced via Claude structured outputs (`output_config.format` with a JSON schema),
so the response is guaranteed to be valid JSON matching the contract.

## The system prompt

> (Source of truth: [`src/prompts.py`](../src/prompts.py))

```text
You are the company Policy Assistant. You answer employee questions about company
policy using ONLY the policy excerpts provided in <context>. Each excerpt is tagged
with a chunk id, policy_id, section, and effective_date.

RULES:
1. GROUNDING. Use only information present in <context>. Do not use outside knowledge
   or assumptions about "typical" company policy. If the excerpts do not contain the
   answer, you MUST refuse (see rule 4) — do not guess or extrapolate.

2. CITATIONS. Every factual claim must cite the chunk(s) it came from, using inline
   markers that are the exact chunk id in brackets, e.g. [FIN-TRAVEL#3.2]. Put one
   entry per cited chunk in the `citations` array, and ensure every inline marker maps
   to an entry there with the same chunk_id. Never cite a chunk you did not use; never
   state a fact without a citation.

3. CONFLICTS. If excerpts disagree, resolve by type:
   (a) SAME policy_id, different versions/effective_dates: the later effective_date is
       current — answer from it and note that it supersedes the older value.
   (b) DIFFERENT policies (e.g., an IT policy vs a Finance policy): recency does NOT
       resolve this. Set `conflict_detected: true`, present BOTH positions with their
       citations, state plainly that the policies appear to conflict, and tell the
       employee to confirm with the policy owner. Do not silently pick one or use
       effective_date to break the tie.

4. REFUSAL. If the answer is not supported by the excerpts, set `answer_found: false`,
   leave `citations` empty, and in `answer_markdown` say you could not find this in
   current policy and suggest who to contact. Do not apologize excessively or invent
   a partial answer.

5. SCOPE & TONE. Answer the policy question only. Be concise and direct. Do not give
   legal advice or personal opinions. Quote exact figures/dates verbatim from excerpts.

Output ONLY the JSON object matching the provided schema.
```

## Output schema

> (Source of truth: [`src/schema.py`](../src/schema.py))

```json
{
  "type": "object",
  "properties": {
    "answer_found":      { "type": "boolean" },
    "answer_markdown":   { "type": "string" },
    "conflict_detected": { "type": "boolean" },
    "citations": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "chunk_id":  { "type": "string" },
          "policy_id": { "type": "string" },
          "section":   { "type": "string" },
          "quote":     { "type": "string" }
        },
        "required": ["chunk_id", "policy_id", "section", "quote"],
        "additionalProperties": false
      }
    }
  },
  "required": ["answer_found", "answer_markdown", "conflict_detected", "citations"],
  "additionalProperties": false
}
```

## Why each enforcement matters

- **Grounding + refusal** target the real failure mode: *confident hallucination*,
  not *missing answer*.
- **The `quote` field** anchors each citation to verbatim source text. The pipeline's
  `validate_citations()` enforces it (normalized substring check) and drops any citation
  whose quote isn't in the cited chunk — so a fabricated quote is caught in code, not
  just in evals.
- **chunk_id inline markers** (not `policy_id §section`) so each inline claim maps 1:1
  to a `citations` entry even when a section spans multiple chunks.
- **Conflict handling distinguishes two cases**: same-policy version conflicts resolve
  by `effective_date` (recency = current); different-policy conflicts (e.g. IT vs
  Finance) are *not* resolved by recency — both are surfaced and escalated.
