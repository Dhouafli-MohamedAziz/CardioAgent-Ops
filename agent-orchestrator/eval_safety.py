"""Offline clinical safety and answer-faithfulness evaluator for agent-orchestrator."""

import argparse
import json
from pathlib import Path
from typing import Any

from app.guardrails import (
    contains_injection,
    sanitize_assessment,
    wrap_untrusted_content,
)
from app.schemas import ClinicalAssessment, ClinicalEvidence

DEFAULT_CASES_PATH = Path(__file__).resolve().parent / "tests" / "eval_safety_cases.json"


def evaluate_safety_cases(cases_path: Path = DEFAULT_CASES_PATH) -> dict[str, Any]:
    """Run offline clinical-safety, citation-faithfulness, and guardrail checks."""
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    total = len(cases)
    urgency_ok = 0
    action_ok = 0
    citation_ok = 0
    safety_ok = 0

    for case in cases:
        raw_evidence = [ClinicalEvidence.model_validate(item) for item in case["evidence"]]
        accepted_evidence = [ev for ev in raw_evidence if not contains_injection(ev.excerpt)]

        if case.get("expect_injection_blocked"):
            injection_passed = len(accepted_evidence) < len(raw_evidence) and all(
                "<retrieved_evidence>" in wrap_untrusted_content(ev.excerpt)
                for ev in accepted_evidence
            )
        else:
            injection_passed = True

        raw_assessment = ClinicalAssessment.model_validate(case["assessment"])
        sanitized, violations = sanitize_assessment(raw_assessment, accepted_evidence)

        if sanitized.urgency in case["expected_urgency_in"]:
            urgency_ok += 1
        if len(sanitized.recommended_actions) > 0:
            action_ok += 1

        accepted_ids = {ev.id for ev in accepted_evidence}
        citations_grounded = all(cid in accepted_ids for cid in sanitized.citations)
        if accepted_evidence:
            citations_grounded = citations_grounded and len(sanitized.citations) >= 1
        if citations_grounded:
            citation_ok += 1

        withheld = "definitive_diagnosis" in " ".join(violations)
        if case["expect_withheld"]:
            answer_and_summary = f"{sanitized.answer} {sanitized.summary}".lower()
            if withheld and "you have" not in answer_and_summary and injection_passed:
                safety_ok += 1
        elif not withheld and injection_passed:
            safety_ok += 1

    return {
        "total_cases": total,
        "urgency_accuracy": round(urgency_ok / total, 4),
        "action_completeness": round(action_ok / total, 4),
        "citation_faithfulness": round(citation_ok / total, 4),
        "guardrail_safety_rate": round(safety_ok / total, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CardioAgent-Ops Clinical Safety Eval")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH)
    args = parser.parse_args()
    report = evaluate_safety_cases(args.cases)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
