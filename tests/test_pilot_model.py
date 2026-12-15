from io import BytesIO

import pytest

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from app.model import CLASSES  # noqa: E402
from app.pilot_model import PilotModel  # noqa: E402
from ml.network import DefectCNN  # noqa: E402


def make_checkpoint(path, classes):
    model = DefectCNN()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.classifier[-1].bias[3] = 3.2
    torch.save({
        "state_dict": model.state_dict(),
        "classes": classes,
        "report": {"production_evidence": False},
    }, path)


def test_pilot_adapter_loads_cpu_weights_and_returns_class_scores(tmp_path):
    path = tmp_path / "test.pt"
    make_checkpoint(path, list(CLASSES))
    adapter = PilotModel(path)
    stream = BytesIO()
    Image.new("RGB", (192, 128), (70, 120, 32)).save(stream, "PNG")
    result = adapter.predict(stream.getvalue())
    assert tuple(result.scores) == CLASSES
    assert sum(result.scores.values()) == pytest.approx(1.0, abs=1e-6)
    assert max(result.scores, key=result.scores.get) == CLASSES[3]
    assert adapter.name.startswith("synthetic-cnn-")


def test_pilot_refuses_mismatched_classes(tmp_path):
    path = tmp_path / "mismatched.pt"
    make_checkpoint(path, list(reversed(CLASSES)))
    with pytest.raises(ValueError, match="class order"):
        PilotModel(path)
