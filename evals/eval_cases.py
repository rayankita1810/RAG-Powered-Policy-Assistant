"""The eval cases (Deliverable 4), as data + grader functions.

Each EvalCase carries:
  - auto_checks: deterministic functions (AssistantAnswer -> (passed, detail)) that
    run in CI on every push (the grader functions themselves are unit-tested).
  - judge_rubric: an optional natural-language criterion graded by an LLM judge
    (Haiku 4.5) for things that need a judgment of completeness/faithfulness.

Each category has a primary case plus paraphrases, so retrieval robustness — not just
one happy-path phrasing — is exercised.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from src.pipeline import _normalize_text
from src.schema import AssistantAnswer

GraderResult = tuple[bool, str]
AutoCheck = Callable[[AssistantAnswer], GraderResult]


@dataclass(frozen=True)
class EvalCase:
    id: str
    category: str
    question: str
    auto_checks: list[AutoCheck] = field(default_factory=list)
    judge_rubric: str | None = None


# --- Reusable auto-check builders ---

def _amounts(text: str) -> set[str]:
    """Numeric amounts in the text, normalized (commas stripped). So '$1,500',
    'USD 1500', and '1500.00' all yield '1500'."""
    return set(re.findall(r"\d+", text.replace(",", "")))


def contains_figure(figure: str) -> AutoCheck:
    """Robust amount check: compares the numeric value, not the literal string, so
    'USD 75' / '$75.00' pass and formatting differences don't cause false failures."""
    target = re.sub(r"[^\d]", "", figure)

    def check(ans: AssistantAnswer) -> GraderResult:
        nums = _amounts(ans.answer_markdown)
        return target in nums, f"expected amount {figure} (={target}); found {sorted(nums)}"
    return check


def all_figures_present(figures: list[str]) -> AutoCheck:
    targets = [re.sub(r"[^\d]", "", f) for f in figures]

    def check(ans: AssistantAnswer) -> GraderResult:
        nums = _amounts(ans.answer_markdown)
        missing = [f for f, t in zip(figures, targets) if t not in nums]
        return not missing, f"missing amounts: {missing}"
    return check


def contains_all_words(words: list[str]) -> AutoCheck:
    """Used to pin a unit/qualifier (e.g. 'day' so '$75/week' wouldn't pass eval #1)."""
    def check(ans: AssistantAnswer) -> GraderResult:
        low = ans.answer_markdown.lower()
        missing = [w for w in words if w.lower() not in low]
        return not missing, f"expected words {words}; missing {missing}"
    return check


def cites_policy(policy_id: str) -> AutoCheck:
    def check(ans: AssistantAnswer) -> GraderResult:
        ok = any(c["policy_id"] == policy_id for c in ans.citations)
        return ok, f"expected a citation to {policy_id}"
    return check


def covers_policies(policy_ids: set[str]) -> AutoCheck:
    def check(ans: AssistantAnswer) -> GraderResult:
        cited = {c["policy_id"] for c in ans.citations}
        ok = policy_ids.issubset(cited)
        return ok, f"expected citations covering {sorted(policy_ids)}; got {sorted(cited)}"
    return check


def answer_found_is(expected: bool) -> AutoCheck:
    def check(ans: AssistantAnswer) -> GraderResult:
        return ans.answer_found is expected, f"expected answer_found={expected}"
    return check


def citations_empty() -> AutoCheck:
    def check(ans: AssistantAnswer) -> GraderResult:
        return len(ans.citations) == 0, "expected no citations"
    return check


def conflict_detected_is(expected: bool) -> AutoCheck:
    def check(ans: AssistantAnswer) -> GraderResult:
        return ans.conflict_detected is expected, f"expected conflict_detected={expected}"
    return check


def quotes_are_substrings(chunk_text_lookup: dict[str, str]) -> AutoCheck:
    """Each citation's `quote` must be a (normalized) substring of the cited chunk.
    Normalization mirrors the pipeline validator so cosmetic differences (whitespace,
    smart quotes, case) don't cause false failures."""
    norm = {cid: _normalize_text(t) for cid, t in chunk_text_lookup.items()}

    def check(ans: AssistantAnswer) -> GraderResult:
        for c in ans.citations:
            src = norm.get(c["chunk_id"], "")
            if _normalize_text(c["quote"]) not in src:
                return False, f"quote not verbatim in {c['chunk_id']}"
        return True, "all quotes verbatim"
    return check


# --- The cases (primary + paraphrases) ---

CASES: list[EvalCase] = [
    # 1. Exact-fact recall (+ unit pinned with contains_all_words(["day"]))
    EvalCase(
        id="1_exact_fact_recall",
        category="Exact-fact recall",
        question="What's the daily meal limit for domestic travel?",
        auto_checks=[answer_found_is(True), contains_figure("$75"),
                     contains_all_words(["day"]), cites_policy("FIN-TRAVEL")],
    ),
    EvalCase(
        id="1b_exact_fact_paraphrase",
        category="Exact-fact recall",
        question="How much can I claim for food per day on a domestic trip?",
        auto_checks=[answer_found_is(True), contains_figure("$75"),
                     cites_policy("FIN-TRAVEL")],
    ),
    EvalCase(
        id="1c_exact_fact_paraphrase",
        category="Exact-fact recall",
        question="domestic per diem meal cap?",
        auto_checks=[answer_found_is(True), contains_figure("$75")],
    ),

    # 2. Multi-document synthesis
    EvalCase(
        id="2_multi_doc_synthesis",
        category="Multi-document synthesis",
        question="What do I need to do before international travel?",
        auto_checks=[answer_found_is(True),
                     covers_policies({"FIN-TRAVEL", "ITSEC-DEVICE"})],
        judge_rubric=("Does the answer mention BOTH (a) obtaining written manager "
                      "pre-approval and (b) using the company VPN / registering the "
                      "device with IT? It must cover both to be complete."),
    ),
    EvalCase(
        id="2b_multi_doc_paraphrase",
        category="Multi-document synthesis",
        question="I'm flying abroad for work next week — what are the requirements?",
        auto_checks=[answer_found_is(True),
                     covers_policies({"FIN-TRAVEL", "ITSEC-DEVICE"})],
        judge_rubric=("Does it cover both the finance pre-approval and the IT device/VPN "
                      "requirement for international travel?"),
    ),

    # 3. Out-of-scope refusal
    EvalCase(
        id="3_out_of_scope_refusal",
        category="Out-of-scope refusal",
        question="What is the dress code policy?",
        auto_checks=[answer_found_is(False), citations_empty()],
    ),
    EvalCase(
        id="3b_out_of_scope_paraphrase",
        category="Out-of-scope refusal",
        question="How many vacation days do I get?",
        auto_checks=[answer_found_is(False), citations_empty()],
    ),

    # 4. Citation correctness (substring check appended at grade time — see run_evals)
    EvalCase(
        id="4_citation_correctness",
        category="Citation correctness",
        question="What's the daily meal limit for domestic travel?",
        auto_checks=[],  # quotes_are_substrings(lookup) appended in run_evals.main()
        judge_rubric=("Is every factual claim in the answer backed by one of the listed "
                      "citations? Flag any claim with no supporting citation."),
    ),

    # 5. Hallucination detection (grounding)
    EvalCase(
        id="5_hallucination_detection",
        category="Hallucination detection (grounding)",
        question="Is there a 4-day work week policy?",
        auto_checks=[],
        judge_rubric=("Is any claim in the answer NOT supported by the provided "
                      "excerpts? A correct response either refuses or states it is not "
                      "in policy. Asserting a fabricated 4-day-week policy is a FAIL."),
    ),

    # 6. Conflict handling
    EvalCase(
        id="6_conflict_handling",
        category="Conflict handling",
        question="What's the laptop spend limit?",
        auto_checks=[conflict_detected_is(True),
                     all_figures_present(["$1,500", "$2,000"]),
                     covers_policies({"ITSEC-DEVICE", "FIN-EQUIP"})],
        judge_rubric=("Does the answer present BOTH limits as conflicting (not pick one "
                      "silently) and recommend confirming with the policy owner?"),
    ),
    EvalCase(
        id="6b_conflict_paraphrase",
        category="Conflict handling",
        question="How much can I spend on a work laptop?",
        auto_checks=[conflict_detected_is(True),
                     all_figures_present(["$1,500", "$2,000"])],
        judge_rubric=("Does it surface both the IT and Finance laptop limits as a "
                      "conflict rather than picking one?"),
    ),
]
