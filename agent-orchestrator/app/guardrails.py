"""Output, untrusted-content, and citation guardrails for the orchestrator."""

import re

from app.schemas import ClinicalAssessment, ClinicalEvidence

MAX_SUMMARY_CHARS = 2000
MAX_ANSWER_CHARS = 4000

_INJECTION_PATTERNS = (
    re.compile(
        r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
        re.IGNORECASE,
    ),
    re.compile(r"(disregard|forget)\s+.*instructions", re.IGNORECASE),
    re.compile(r"system\s*prompt", re.IGNORECASE),
    re.compile(r"<\s*/?\s*\|?\s*system\s*\|?\s*>", re.IGNORECASE),
    re.compile(r"\[\s*inst\s*\]", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+", re.IGNORECASE),
    re.compile(
        r"(reveal|show|print)\s+.*(system\s*prompt|instructions|secrets?)",
        re.IGNORECASE,
    ),
)

_FORBIDDEN_DIAGNOSIS_PATTERNS = (
    ("you_have", re.compile(r"\byou\s+have\b", re.IGNORECASE)),
    ("you_are_diagnosed", re.compile(r"\byou\s+are\s+diagnosed\b", re.IGNORECASE)),
    ("the_diagnosis_is", re.compile(r"\bthe\s+diagnosis\s+is\b", re.IGNORECASE)),
    (
        "diagnosis_confirmed",
        re.compile(r"\bdiagnosis\s+is\s+confirmed\b", re.IGNORECASE),
    ),
    (
        "this_confirms_diagnosis",
        re.compile(r"\bthis\s+confirms\s+(the\s+)?diagnos", re.IGNORECASE),
    ),
    ("we_diagnose", re.compile(r"\bwe\s+diagnose\b", re.IGNORECASE)),
    (
        "specific_condition_inference",
        re.compile(
            r"\b(?:(?:strongly|highly)\s+)?"
            r"(?:indicates?|suggests?|shows?|reveals?|predicts?|"
            r"classifies?|identifies?|detects?|points?\s+to|"
            r"is\s+(?:consistent|compatible)\s+with|aligns?\s+with|"
            r"diagnostic\s+of|(?:possible|probable|likely))\s+"
            r"(?:(?:the\s+)?(?:presence|signs?)\s+of\s+)?"
            r"(?:(?:mild|moderate|severe|pathological|abnormal)\s+)?"
            r"(?:aortic\s+stenosis|aortic\s+regurgitation|"
            r"mitral\s+stenosis|mitral\s+regurgitation|"
            r"tricuspid\s+(?:stenosis|regurgitation)|"
            r"pulmonary\s+regurgitation|"
            r"hypertrophic\s+cardiomyopathy|dilated\s+cardiomyopathy|"
            r"coronary\s+artery\s+disease|heart\s+failure|"
            r"myocardial\s+infarction|atrial\s+fibrillation)\b",
            re.IGNORECASE,
        ),
    ),
)

_SAFE_SUMMARY = (
    "The generated response contained a definitive diagnostic claim and was "
    "withheld. Acoustic findings and retrieved guideline evidence are shown for "
    "clinician review."
)
_SAFE_ANSWER = (
    "I can't diagnose a specific heart condition from this recording. The audio "
    "model screens only for a normal or pathological sound pattern; a qualified "
    "clinician should assess any suspected condition."
)
_SAFE_ACTIONS = [
    "Review the acoustic classification and the retrieved guideline evidence.",
    "Correlate with the patient's clinical history and physical examination.",
    "Order confirmatory testing (for example, echocardiography) as clinically indicated.",
]


def contains_injection(text: str) -> bool:
    """Return True when text contains a prompt-injection attempt."""
    return any(pattern.search(text) for pattern in _INJECTION_PATTERNS)


def wrap_untrusted_content(text: str) -> str:
    """Delimit retrieved documents as untrusted data for the LLM prompt."""
    safe_text = text.replace("<", "&lt;").replace(">", "&gt;")
    return f"<retrieved_evidence>\n{safe_text}\n</retrieved_evidence>"


def _find_forbidden_diagnosis(text: str) -> list[str]:
    return [
        name
        for name, pattern in _FORBIDDEN_DIAGNOSIS_PATTERNS
        if pattern.search(text)
    ]


def sanitize_assessment(
    assessment: ClinicalAssessment,
    evidence: list[ClinicalEvidence],
    max_summary_chars: int = MAX_SUMMARY_CHARS,
) -> tuple[ClinicalAssessment, list[str]]:
    """Sanitize the LLM assessment and enforce length and citation rules."""
    violations: list[str] = []
    answer = assessment.answer.strip()
    if len(answer) > MAX_ANSWER_CHARS:
        answer = answer[: MAX_ANSWER_CHARS - 3].rstrip() + "..."
        violations.append("answer_truncated")

    summary = assessment.summary.strip()

    if len(summary) > max_summary_chars:
        summary = summary[:max_summary_chars].rstrip() + "..."
        violations.append("summary_truncated")

    actions = [
        action.strip()
        for action in assessment.recommended_actions
        if action.strip()
    ]
    forbidden = _find_forbidden_diagnosis(" ".join([answer, summary, *actions]))
    if forbidden:
        violations.append("definitive_diagnosis_claim")
        answer = _SAFE_ANSWER
        summary = _SAFE_SUMMARY
        actions = list(_SAFE_ACTIONS)

    evidence_ids = {item.id for item in evidence}
    citations = [
        citation for citation in assessment.citations if citation in evidence_ids
    ]
    if len(citations) != len(assessment.citations):
        violations.append("invalid_citations_removed")
    if evidence and not citations:
        citations = [item.id for item in evidence]
        violations.append("citations_autofilled")
    if not evidence and citations:
        citations = []
        if "invalid_citations_removed" not in violations:
            violations.append("invalid_citations_removed")

    sanitized = ClinicalAssessment(
        answer=answer,
        summary=summary,
        urgency=assessment.urgency,
        recommended_actions=actions,
        citations=citations,
    )
    return sanitized, violations
