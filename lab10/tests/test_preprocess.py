"""Unit tests of the preprocessing and the input schema."""
import numpy as np
import pytest

from preprocess import HIGH, LOW, InputError, check_image, denormalize, input_hash, normalize, softmax


def test_normalize_maps_black_and_white_to_the_schema_bounds():
    image = normalize(np.array([[0, 255]], dtype=np.uint8))
    assert image.dtype == np.float32
    assert image[0, 0] == pytest.approx(LOW, abs=1e-6)
    assert image[0, 1] == pytest.approx(HIGH, abs=1e-6)


def test_denormalize_inverts_normalize():
    pixels = np.random.default_rng(0).integers(0, 256, (28, 28))
    assert np.allclose(denormalize(normalize(pixels)), pixels / 255.0, atol=1e-6)


def test_normalize_rejects_values_outside_0_255():
    with pytest.raises(InputError):
        normalize(np.array([300.0]))


def test_check_image_accepts_a_valid_image_and_returns_the_model_shape(test_set):
    image = check_image(normalize(test_set[0][0]).tolist())
    assert image.shape == (1, 1, 28, 28)
    assert image.dtype == np.float32


@pytest.mark.parametrize("bad, message", [
    (np.zeros((28, 27)), "shape"),
    (np.zeros((1, 28, 28)), "shape"),
    (np.zeros(784), "shape"),
    (np.full((28, 28), 5.0), "values must lie"),
    (np.full((28, 28), -2.0), "values must lie"),
    (np.full((28, 28), np.nan), "NaN"),
])
def test_check_image_rejects_bad_shape_and_range(bad, message):
    with pytest.raises(InputError, match=message):
        check_image(bad)


def test_check_image_rejects_raw_pixels_instead_of_normalised_ones(test_set):
    with pytest.raises(InputError, match="values must lie"):
        check_image(test_set[0][0].astype(float))   # the most likely client mistake


def test_softmax_gives_probabilities():
    p = softmax(np.array([[1.0, 2.0, 3.0]]))
    assert p.sum() == pytest.approx(1.0)
    assert p.argmax() == 2


def test_input_hash_is_stable_and_distinguishes_images():
    a = np.zeros((1, 1, 28, 28), np.float32)
    b = a.copy()
    b[0, 0, 0, 0] = 1
    assert input_hash(a) == input_hash(a.copy())
    assert input_hash(a) != input_hash(b)
    assert len(input_hash(a)) == 16
