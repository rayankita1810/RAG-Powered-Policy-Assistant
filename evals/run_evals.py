"""Eval harness (Deliverable 4).

  python -m evals.run_evals --list     # show the six cases + grading strategy (no API)
  python -m evals.run_evals            # run them (needs retrieval wired + API key)

Grading split:
  - auto_checks run deterministically (CI on every commit).
  - judge_rubric is graded by an LLM-as-judge on Haiku 4.5 — used only for
    completeness / faithfulness criteria that can't be checked deterministically.
"""
from __future__ import annotations

import argparse
import json
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import anthropic

from src.config import JUDGE_MODEL
from src.pipeline import answer_question
from src.schema import AssistantAnswer

from .eval_cases import CASES, EvalCase, quotes_are_substrings

logger = logging.getLogger("policy_assistant.evals")

JUDGE_SYSTEM = (
    "You are a strict grader for a policy-assistant QA system. You are given a "
    "question, the assistant's answer, its citations, and a single yes/no criterion. "
    'Respond ONLY with JSON: {"passed": bool, "reason": "<one sentence>"}.'
)


def run_judge(client: "anthropic.Anthropic", case: EvalCase,
              ans: AssistantAnswer) -> tuple[bool, str]:
    """Grade a case's judge_rubric with Haiku 4.5."""
    payload = {
        "question": case.question,
        "answer_markdown": ans.answer_markdown,
        "citations": ans.citations,
        "answer_found": ans.answer_found,
        "conflict_detected": ans.conflict_detected,
        "criterion": case.judge_rubric,
    }
    resp = client.messages.create(
        model=JUDGE_MODEL,
        max_tokens=256,
        system=JUDGE_SYSTEM,
        messages=[{"role": "user", "content": json.dumps(payload)}],
        output_config={"format": {"type": "json_schema", "schema": {
            "type": "object",
            "properties": {"passed": {"type": "boolean"},
                           "reason": {"type": "string"}},
            "required": ["passed", "reason"],
            "additionalProperties": False,
        }}},
    )
    raw = next(b.text for b in resp.content if b.type == "text")
    data = json.loads(raw)
    return data["passed"], data["reason"]


def run_case(client: "anthropic.Anthropic", case: EvalCase) -> bool:
    """Run one case: generate an answer, apply auto checks, then the judge."""
    ans = answer_question(client, case.question)
    passed_all = True

    for check in case.auto_checks:
        ok, detail = check(ans)
        status = "PASS" if ok else "FAIL"
        print(f"    [auto]  {status}  {detail}")
        passed_all &= ok

    if case.judge_rubric:
        ok, reason = run_judge(client, case, ans)
        status = "PASS" if ok else "FAIL"
        print(f"    [judge] {status}  {reason}")
        passed_all &= ok

    return passed_all


def list_cases() -> None:
    for case in CASES:
        strategies = []
        if case.auto_checks:
            strategies.append(f"{len(case.auto_checks)} auto check(s)")
        if case.judge_rubric:
            strategies.append("LLM-judge")
        print(f"  {case.id:28s} [{case.category}]")
        print(f"      Q: {case.question}")
        print(f"      grading: {', '.join(strategies) or 'see notes'}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Policy Assistant eval harness")
    parser.add_argument("--list", action="store_true",
                        help="List cases and grading strategy without running.")
    args = parser.parse_args()

    if args.list:
        list_cases()
        return

    import anthropic

    from demo import local_store

    # Self-contained run: use the in-memory backend, and wire eval #4's substring
    # check now that we have the chunk texts to compare against.
    local_store.activate()
    chunk_text = {d.base[0]: d.base[6] for d in local_store._DOCS}
    for case in CASES:
        if case.id.startswith("4"):
            case.auto_checks.append(quotes_are_substrings(chunk_text))

    logging.basicConfig(level=logging.INFO)
    client = anthropic.Anthropic()

    total = passed = 0
    for case in CASES:
        print(f"\n{case.id} [{case.category}]")
        ok = run_case(client, case)
        total += 1
        passed += int(ok)
        print(f"  => {'PASS' if ok else 'FAIL'}")

    print(f"\n{passed}/{total} cases passed.")


if __name__ == "__main__":
    main()
