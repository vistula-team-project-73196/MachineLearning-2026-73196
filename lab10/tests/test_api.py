"""API tests through FastAPI's TestClient: health, a valid prediction, clear 400s, the request log."""
import json

import numpy as np
import pytest

import service
from preprocess import normalize


def body(image) -> dict:
    return {"image": np.asarray(image).tolist()}


def test_health_reports_the_loaded_model(client, card):
    answer = client.get("/health")
    assert answer.status_code == 200
    data = answer.json()
    assert data["status"] == "ok"
    assert data["model"] == "model.onnx"
    assert card["sha256"].startswith(data["model_sha256"])


def test_predict_returns_ten_probabilities_and_the_right_class(client, test_set):
    images, labels = test_set
    answer = client.post("/predict", json=body(normalize(images[0])))
    assert answer.status_code == 200
    data = answer.json()
    assert len(data["probabilities"]) == 10
    assert sum(data["probabilities"]) == pytest.approx(1.0, abs=1e-5)
    assert data["class_id"] == int(np.argmax(data["probabilities"]))
    assert data["confidence"] == pytest.approx(max(data["probabilities"]))
    assert data["class_id"] == int(labels[0])


def test_model_is_loaded_once_not_per_request(client, test_set):
    session = service.app.state.session
    for i in range(3):
        client.post("/predict", json=body(normalize(test_set[0][i])))
    assert service.app.state.session is session
    assert service.app.state.loads == 1


@pytest.mark.parametrize("payload, expected", [
    ({"image": np.zeros((28, 27)).tolist()}, "shape 28x28"),
    ({"image": np.zeros((14, 14)).tolist()}, "shape 28x28"),
    ({"image": np.full((28, 28), 9.0).tolist()}, "values must lie"),
    ({"image": np.full((28, 28), 255.0).tolist()}, "values must lie"),
    ({"image": "not an image"}, "body must be JSON"),
    ({"pixels": np.zeros((28, 28)).tolist()}, "body must be JSON"),
    ({}, "body must be JSON"),
])
def test_bad_input_gets_a_clear_400(client, payload, expected):
    answer = client.post("/predict", json=payload)
    assert answer.status_code == 400
    assert expected in answer.json()["detail"]


def test_body_that_is_not_json_gets_400(client):
    answer = client.post("/predict", content=b"hello", headers={"content-type": "application/json"})
    assert answer.status_code == 400


def test_every_prediction_is_logged(client, log_path, test_set):
    before = len(log_path.read_text(encoding="utf-8").splitlines()) if log_path.exists() else 0
    client.post("/predict", json=body(normalize(test_set[0][5])))
    client.post("/predict", json={"image": [[0.0]]})            # rejected requests are not logged
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == before + 1
    record = json.loads(lines[-1])
    assert set(record) >= {"time", "input_hash", "prediction", "confidence", "latency_ms", "input_mean"}
    assert 0 <= record["input_mean"] <= 1
