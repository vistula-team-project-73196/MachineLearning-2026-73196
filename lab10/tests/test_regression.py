"""Regression test: accuracy on the fixed 1000 test images must not fall below the threshold,
which is the Lab 8 accuracy of this model minus 0.02 (model/model.json)."""
import numpy as np

from preprocess import normalize


def test_accuracy_on_fixed_1000_images_is_above_threshold(client, card, test_set):
    images, labels = test_set
    assert len(images) == 1000
    session = client.app.state.session
    name = session.get_inputs()[0].name
    inputs = normalize(images).reshape(-1, 1, 28, 28)
    logits = np.concatenate([session.run(None, {name: inputs[i:i + 250]})[0] for i in range(0, 1000, 250)])
    accuracy = float((logits.argmax(axis=1) == labels).mean())
    print(f"accuracy on the fixed 1000 images: {accuracy:.4f}, threshold {card['regression_threshold']}")
    assert accuracy >= card["regression_threshold"]


def test_api_and_direct_model_agree(client, test_set):
    """The service must answer what the model computes: catches a preprocessing mismatch in the API."""
    images, _ = test_set
    session = client.app.state.session
    name = session.get_inputs()[0].name
    for i in range(20):
        direct = int(session.run(None, {name: normalize(images[i]).reshape(1, 1, 28, 28)})[0].argmax())
        served = client.post("/predict", json={"image": normalize(images[i]).tolist()}).json()["class_id"]
        assert served == direct
