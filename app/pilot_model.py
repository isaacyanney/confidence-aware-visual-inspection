"""Experimental, CPU-only inference using the project's trusted CNN checkpoint."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import torch
from PIL import Image, ImageOps

from app.model import CLASSES, Prediction
from ml.network import DefectCNN


class PilotModel:
    def __init__(self, path: Path) -> None:
        torch.set_num_threads(1)
        contents = path.read_bytes()
        checkpoint = torch.load(io.BytesIO(contents), map_location="cpu", weights_only=True)
        if checkpoint["classes"] != list(CLASSES):
            raise ValueError("Checkpoint class order does not match the service.")
        if checkpoint["report"].get("production_evidence") is not False:
            raise ValueError("Expected the synthetic pilot checkpoint.")
        self.model = DefectCNN()
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.name = f"synthetic-cnn-{hashlib.sha256(contents).hexdigest()[:12]}"

    def predict(self, image_bytes: bytes) -> Prediction:
        with Image.open(io.BytesIO(image_bytes)) as source:
            image = ImageOps.exif_transpose(source).convert("L").resize(
                (64, 64), Image.Resampling.BILINEAR
            )
            values = torch.tensor(list(image.getdata()), dtype=torch.float32)
        with torch.inference_mode():
            scores = self.model(values.reshape(1, 1, 64, 64) / 255).softmax(dim=1)[0].tolist()
        return Prediction(scores=dict(zip(CLASSES, scores)))
