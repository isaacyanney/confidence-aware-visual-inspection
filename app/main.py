from __future__ import annotations

import io
import os
import time
import uuid

from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from app.model import CLASSES, SyntheticModelAdapter

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
REVIEW_THRESHOLD = float(os.getenv("INSPECTION_REVIEW_THRESHOLD", "0.60"))
if not 0 < REVIEW_THRESHOLD <= 1:
    raise ValueError("INSPECTION_REVIEW_THRESHOLD must be in (0, 1].")
MAX_PIXELS = 12_000_000
ALLOWED_FORMATS = {"JPEG", "PNG"}

app = FastAPI(
    title="Confidence-Aware Visual Inspection",
    version="1.0.0",
    description="Portfolio API demonstrating explicit uncertainty handling.",
)
checkpoint = os.getenv("INSPECTION_CHECKPOINT")
if checkpoint:
    from app.pilot_model import PilotModel

    model = PilotModel(Path(checkpoint))
else:
    model = SyntheticModelAdapter()


@app.get("/", include_in_schema=False)
def operator_workbench() -> FileResponse:
    return FileResponse(Path(__file__).with_name("workbench.html"))


@app.get("/pilot/info")
def pilot_info() -> dict:
    return {
        "model_id": model.name,
        "mode": "synthetic-cnn" if checkpoint else "contract-test",
        "review_threshold": REVIEW_THRESHOLD,
        "classes": list(CLASSES),
    }


@app.get("/pilot/sample/{sample_id}")
def sample(sample_id: int) -> Response:
    if not checkpoint or sample_id not in range(len(CLASSES)):
        raise HTTPException(status_code=404, detail="Sample not available.")
    from ml.synthetic_data import SyntheticDefectDataset

    tensor, _ = SyntheticDefectDataset(samples_per_class=1, seed=5001)[sample_id]
    image = Image.frombytes("L", (64, 64), bytes((tensor * 255).byte().flatten().tolist()))
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return Response(content=stream.getvalue(), media_type="image/png")



class HealthResponse(BaseModel):
    status: str
    adapter: str
    production_model_loaded: bool


class PredictionResponse(BaseModel):
    request_id: str
    predicted_class: str
    confidence: float
    decision: str
    inference_ms: float
    scores: dict[str, float]


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        adapter=model.name,
        production_model_loaded=False,
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    started = time.perf_counter()
    image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if not image_bytes:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The uploaded image exceeds 5 MiB.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as image:
            if image.format not in ALLOWED_FORMATS:
                raise HTTPException(status_code=415, detail="Only JPEG and PNG images are accepted.")
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(status_code=413, detail="Image exceeds 12 megapixels.")
            image.verify()
        with Image.open(io.BytesIO(image_bytes)) as image:
            image.load()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=415, detail="The upload is not a valid image.") from exc

    result = await run_in_threadpool(model.predict, image_bytes)
    predicted_class, confidence = max(result.scores.items(), key=lambda item: item[1])
    if predicted_class not in CLASSES:
        raise HTTPException(status_code=500, detail="The adapter returned an unknown class.")

    return PredictionResponse(
        request_id=str(uuid.uuid4()),
        predicted_class=predicted_class,
        confidence=confidence,
        decision="classified" if confidence >= REVIEW_THRESHOLD else "review_required",
        inference_ms=round((time.perf_counter() - started) * 1000, 3),
        scores=result.scores,
    )
