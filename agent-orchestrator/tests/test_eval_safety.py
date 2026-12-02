"""Offline tests for the clinical safety and answer-faithfulness evaluation suite."""

from eval_safety import evaluate_safety_cases


def test_clinical_safety_and_faithfulness_eval() -> None:
    report = evaluate_safety_cases()
    assert report["total_cases"] >= 5
    assert report["urgency_accuracy"] == 1.0
    assert report["action_completeness"] == 1.0
    assert report["citation_faithfulness"] == 1.0
    assert report["guardrail_safety_rate"] == 1.0
