from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

app = FastAPI(title="CardioAgent-Ops API Gateway", version="0.1.0")

class AnalysisReport(BaseModel):
    filename: str
    size_bytes: int
    prediction: Literal["normal", "abnormal"]
    confidence: float = Field(ge=0.0, le=1.0)
    explanation: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze_pcg", response_model=AnalysisReport)
async def analyze_pcg(file: UploadFile = File(...)):
    data = await file.read()

    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise HTTPException(status_code=400, detail="Not a valid WAV file")

    # Fake result for now: real services will fill this in later
    return AnalysisReport(
        filename=file.filename or "unknown.wav",
        size_bytes=len(data),
        prediction="normal",
        confidence=0.5,
        explanation="Placeholder: the audio engine is not connected yet.",
    )