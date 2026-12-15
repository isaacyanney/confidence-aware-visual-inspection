from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_workbench_is_served() -> None:
    result = client.get("/")
    assert result.status_code == 200
    assert "Inspection Workbench" in result.text
    assert "Record review" in result.text
    assert "Experimental only" in result.text


def test_default_adapter_is_not_offered_as_cnn() -> None:
    info = client.get("/pilot/info").json()
    assert info["mode"] == "contract-test"
    assert len(info["classes"]) == 6
    assert client.get("/pilot/sample/0").status_code == 404


def test_corrupt_png_returns_client_error() -> None:
    result = client.post(
        "/predict", files={"file": ("bad.png", b"\x89PNG\r\n\x1a\n" + b"x" * 50, "image/png")}
    )
    assert result.status_code == 415
