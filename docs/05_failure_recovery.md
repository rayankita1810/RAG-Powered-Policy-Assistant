# Deliverable 5 — Failure Recovery

Three failure modes **specific to this RAG system** (not "the API is down").

## 1. Retrieval miss — the answer exists but we didn't fetch it

The right chunk is in the store, but vector search ranked it below the cutoff, so the
assistant refuses or answers from weaker chunks.

- **Monitoring signal:** rate of `answer_found=false` **combined with** top-chunk
  similarity hovering just under `MIN_SIMILARITY`; spikes in user thumbs-down on
  refused answers; a periodic offline recall eval against a golden Q→chunk set.
- **Fallback:** if top similarity is borderline, widen `k` and lower the threshold for
  a second retrieval pass before refusing; log the query to a "retrieval gap" queue
  for the content team. **Never** paper over it by letting the model answer from
  general knowledge.

## 2. Confident hallucination on a partial match

Some relevant text is retrieved, but the model extrapolates beyond it — fills a gap
with plausible-sounding policy that isn't in the excerpts.

- **Monitoring signal:** the application-layer citation validator firing
  (`dropped_phantom_citations` log line — see [`src/pipeline.py`](../src/pipeline.py));
  judge-eval grounding-failure rate; answers with claims but empty/sparse `citations`.
- **Fallback:** enforce a "no citation → not shown" rule — if the validated citation
  list is empty but `answer_found=true`, downgrade to a refusal in the UI. Sample these
  for the eval set so the prompt can be hardened.

## 3. Stale / superseded policy served as current

An old version of a policy is still in the store and gets cited as if current.

- **Monitoring signal:** answers citing chunks whose `effective_date` is older than a
  newer version of the same `policy_id` present in the store; alerts when a `policy_id`
  has multiple active versions.
- **Fallback:** at ingest, mark superseded versions inactive and filter them out of
  retrieval by default; when versions genuinely overlap in time, route through the
  conflict path (prompt rule 3) rather than guessing. This is mostly a
  **document-hygiene** fix — which is the lead-in to the client message (deliverable 6).
