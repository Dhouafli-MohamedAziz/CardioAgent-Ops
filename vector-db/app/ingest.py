"""Clinical guideline corpus and PDF chunking for vector-db ingestion."""

import re
from pathlib import Path

from pypdf import PdfReader

from app.schemas import GuidelineDocument

SEED_GUIDELINES: list[GuidelineDocument] = [
    GuidelineDocument(
        id="guideline-valve-001",
        title="Normal S1 and S2 Heart Sounds",
        guideline="ESC Clinical Auscultation Reference",
        section="2.1 Physiological Heart Sounds",
        content=(
            "Normal cardiac auscultation consists of crisp S1 (mitral and tricuspid valve closure) "
            "and S2 (aortic and pulmonary valve closure) sounds without extra gallops, clicks, or "
            "pathological murmurs. Physiological splitting of S2 may occur during inspiration."
        ),
        recommended_diagnostic="Routine clinical follow-up; no further imaging required if asymptomatic",
        murmur_timing="none",
    ),
    GuidelineDocument(
        id="guideline-valve-004",
        title="Aortic Stenosis Auscultation Criteria",
        guideline="AHA/ACC Guideline for Valvular Heart Disease",
        section="3.1.2 Auscultation",
        content=(
            "Aortic stenosis presents typically with a harsh crescendo-decrescendo midsystolic "
            "ejection murmur heard best at the right upper sternal border radiating to the carotids, "
            "often accompanied by an aortic ejection click and diminished or delayed S2."
        ),
        recommended_diagnostic="Transthoracic Echocardiogram (TTE)",
        murmur_timing="systolic",
    ),
    GuidelineDocument(
        id="guideline-valve-009",
        title="Mitral Regurgitation Differential",
        guideline="ESC Clinical Practice Guidelines",
        section="4.2 Differential Auscultation",
        content=(
            "Holosystolic (pansystolic) blowing murmur best heard at the cardiac apex radiating "
            "to the axilla suggests mitral regurgitation rather than aortic outflow obstruction."
        ),
        recommended_diagnostic="Color Doppler Echocardiography",
        murmur_timing="systolic",
    ),
    GuidelineDocument(
        id="guideline-valve-012",
        title="Aortic Regurgitation Diastolic Murmur",
        guideline="ESC/EACTS Guidelines for Valvular Heart Disease",
        section="5.1 Aortic Regurgitation",
        content=(
            "Early decrescendo high-pitched diastolic murmur heard best at the left sternal border "
            "with the patient leaning forward in full expiration is characteristic of aortic regurgitation."
        ),
        recommended_diagnostic="Transthoracic Echocardiogram (TTE) with Color Doppler",
        murmur_timing="diastolic",
    ),
    GuidelineDocument(
        id="guideline-valve-015",
        title="Mitral Stenosis Diastolic Rumble",
        guideline="ESC/EACTS Guidelines for Valvular Heart Disease",
        section="6.1 Mitral Stenosis",
        content=(
            "Low-pitched mid-diastolic rumbling murmur preceded by an opening snap after S2, "
            "heard best at the apex in the left lateral decubitus position, indicates mitral stenosis."
        ),
        recommended_diagnostic="Transthoracic Echocardiogram (TTE) and valve planimetry",
        murmur_timing="diastolic",
    ),
    GuidelineDocument(
        id="guideline-valve-020",
        title="Hypertrophic Cardiomyopathy Outflow Murmur",
        guideline="ESC Guidelines for Cardiomyopathies",
        section="7.3 Dynamic LVOT Obstruction",
        content=(
            "Systolic crescendo-decrescendo murmur along the left lower sternal border that "
            "increases with Valsalva maneuver or standing and decreases with squatting suggests "
            "hypertrophic obstructive cardiomyopathy."
        ),
        recommended_diagnostic="Transthoracic Echocardiogram (TTE) and 12-lead ECG",
        murmur_timing="systolic",
    ),
    GuidelineDocument(
        id="guideline-valve-023",
        title="Tricuspid Regurgitation Carvallo Sign",
        guideline="ESC Clinical Practice Guidelines",
        section="4.3 Tricuspid Auscultation",
        content=(
            "Holosystolic murmur at the left lower sternal border that increases with "
            "inspiration (Carvallo sign) suggests tricuspid regurgitation; evaluate right "
            "ventricular function and pulmonary artery systolic pressure."
        ),
        recommended_diagnostic="Transthoracic Echocardiogram (TTE) with Doppler",
        murmur_timing="systolic",
    ),
]


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    """Split normalized text into overlapping character windows."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    step = max(chunk_size - overlap, 1)
    chunks: list[str] = []
    for start in range(0, len(cleaned), step):
        chunk = cleaned[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(cleaned):
            break
    return chunks


def _detect_murmur_timing(text: str) -> str | None:
    """Infer systolic/diastolic timing from guideline text when present."""
    lower = text.lower()
    if "systol" in lower:
        return "systolic"
    if "diastol" in lower:
        return "diastolic"
    return None


def extract_pdf_documents(
    pdf_path: Path,
    chunk_size: int = 500,
    overlap: int = 80,
) -> list[GuidelineDocument]:
    """Extract a cardiology PDF page by page and emit parent-linked child chunks.

    Each PDF page is treated as a parent document; its text is split into
    overlapping child chunks that are embedded for similarity search. The full
    page text is carried in ``parent_content`` so Parent Document Retrieval can
    return broader context after a child hit.
    """
    if not pdf_path.is_file():
        return []

    reader = PdfReader(str(pdf_path))
    stem = pdf_path.stem
    docs: list[GuidelineDocument] = []

    for page_idx, page in enumerate(reader.pages):
        page_text = re.sub(r"\s+", " ", page.extract_text() or "").strip()
        if not page_text:
            continue

        parent_id = f"pdf-{stem}-p{page_idx + 1:03d}"
        timing = _detect_murmur_timing(page_text)
        chunks = chunk_text(page_text, chunk_size=chunk_size, overlap=overlap)
        for chunk_idx, chunk in enumerate(chunks):
            docs.append(
                GuidelineDocument(
                    id=f"{parent_id}-c{chunk_idx:03d}",
                    title=f"{stem} (Page {page_idx + 1}, Excerpt {chunk_idx + 1})",
                    guideline=stem,
                    section=f"Page {page_idx + 1} - Chunk {chunk_idx + 1}",
                    content=chunk,
                    recommended_diagnostic=(
                        "Correlate with Transthoracic Echocardiogram (TTE) and clinical exam"
                    ),
                    murmur_timing=timing,
                    parent_id=parent_id,
                    parent_content=page_text,
                    chunk_index=chunk_idx,
                )
            )
    return docs


def load_corpus_documents(
    docs_dir: Path,
    chunk_size: int = 500,
    overlap: int = 80,
) -> list[GuidelineDocument]:
    """Load curated ESC/AHA-ACC seed guidelines plus any PDFs found in docs_dir."""
    documents = list(SEED_GUIDELINES)
    if docs_dir.is_dir():
        for pdf_path in sorted(docs_dir.glob("*.pdf")):
            documents.extend(
                extract_pdf_documents(pdf_path, chunk_size=chunk_size, overlap=overlap)
            )
    return documents
