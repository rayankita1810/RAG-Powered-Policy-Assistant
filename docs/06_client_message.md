# Deliverable 6 — Client Message

> To the client's product owner (~150 words).

---

We've built a v1 Policy Assistant: employees ask plain-language questions and get
answers drawn only from your ~50 policy documents, with a clickable citation for every
claim. It refuses rather than guesses when something isn't in policy, and it flags
cases where two policies disagree instead of silently picking one.

What it won't do well yet: it's only as good as the documents. Scanned or image-only
PDFs, missing section headings, and outdated versions left in the set will cause weak
or "not found" answers — the model can't cite text it can't read. It also doesn't yet
handle complex multi-policy reasoning beyond surfacing conflicts.

To make v2 materially better: clean up document hygiene (searchable text, clear
sections, one current version per policy) and assign an **owner per policy** so we have
someone to route conflicts and gaps to. That single step will lift answer quality more
than any model change.
