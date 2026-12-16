"""Lab 10: input schema of the service and the preprocessing that produces it.

Input schema: one Fashion-MNIST image, 28x28 grayscale, float32, normalised the way the Lab 7
model was trained: (pixel / 255 - MEAN) / STD. Valid values lie in [LOW, HIGH] below.
Output schema: 10 class probabilities that sum to 1.
"""
from __future__ import annotations

import hashlib

import numpy as np

MEAN, STD = 0.2860, 0.3530          # the constants of lab07/src/models.py
SHAPE = (28, 28)
LOW = (0.0 - MEAN) / STD            # a black pixel, about -0.810
HIGH = (1.0 - MEAN) / STD           # a white pixel, about 2.023
TOLERANCE = 1e-3                    # rounding in a client's JSON must not be rejected
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


class InputError(ValueError):
    """The request does not match the input schema; the service answers 400 with this message."""


def normalize(pixels: np.ndarray) -> np.ndarray:
    """Raw pixels 0..255 (uint8 or float) -> float32 in the model's normalised scale."""
    pixels = np.asarray(pixels, dtype=np.float32)
    if pixels.size and (pixels.min() < 0 or pixels.max() > 255):
        raise InputError("raw pixels must lie in 0..255")
    return ((pixels / 255.0 - MEAN) / STD).astype(np.float32)


def denormalize(image: np.ndarray) -> np.ndarray:
    """Normalised image -> intensities 0..1 (what the drift monitor looks at)."""
    return np.asarray(image, dtype=np.float32) * STD + MEAN


def check_image(data) -> np.ndarray:
    """Validate one image against the input schema and return it as float32 (1, 1, 28, 28)."""
    try:
        image = np.asarray(data, dtype=np.float32)
    except (TypeError, ValueError):
        raise InputError("image must be a 28x28 array of numbers") from None
    if image.shape != SHAPE:
        raise InputError(f"image must have shape 28x28, got {'x'.join(map(str, image.shape)) or 'a scalar'}")
    if not np.isfinite(image).all():
        raise InputError("image contains NaN or infinity")
    low, high = float(image.min()), float(image.max())
    if low < LOW - TOLERANCE or high > HIGH + TOLERANCE:
        raise InputError(f"values must lie in [{LOW:.3f}, {HIGH:.3f}] (normalised with mean {MEAN}, std {STD}), "
                         f"got [{low:.3f}, {high:.3f}]")
    return image.reshape(1, 1, *SHAPE)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def input_hash(image: np.ndarray) -> str:
    """Short SHA-256 of the float32 bytes: identifies a repeated input without storing it."""
    return hashlib.sha256(np.ascontiguousarray(image, dtype=np.float32).tobytes()).hexdigest()[:16]
