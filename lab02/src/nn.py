"""Lab 2: a two-hidden-layer network written from scratch in NumPy (no torch, no autograd).

Data, initialisation, forward pass, cross-entropy loss and backward pass live here;
gradcheck.py, train.py and timing.py import them. Running this file directly performs the
sanity checks of items 3 and 4 and writes results/sanity.txt.
"""
import random
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

RESULTS = Path(__file__).resolve().parents[1] / "results"
SEED = 42
WIDTHS = (16, 64)
# The manual's N(0, 0.01) is read as variance 0.01, i.e. standard deviation 0.1.
# Taken literally (std 0.01) the activations shrink to ~1e-4, the network barely learns and
# the gradient check fails on float64 rounding; gradcheck.py and train.py run that as a control.
INIT_STD = 0.1
LITERAL_STD = 0.01


def set_seeds(seed: int = SEED) -> None:
    # torch is not used in this lab, so only Python and NumPy are seeded
    random.seed(seed)
    np.random.seed(seed)


def load_data():
    """Digits scaled to [0, 1], one-hot labels, 70/30 stratified split (1257 / 540 samples).
    Returns X_train, X_test, y_train, y_test, Y_train, Y_test (y: class index, Y: one-hot)."""
    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    Y = np.eye(10)[y]
    return train_test_split(X, y, Y, test_size=0.3, stratify=y, random_state=SEED)


def init_params(width: int, std: float = INIT_STD) -> dict:
    """Weights from a normal distribution with the given std, biases zero.
    Shapes (64, W), (W, W), (W, 10) and (W,), (W,), (10,)."""
    return {
        "W1": np.random.normal(0.0, std, (64, width)), "b1": np.zeros(width),
        "W2": np.random.normal(0.0, std, (width, width)), "b2": np.zeros(width),
        "W3": np.random.normal(0.0, std, (width, 10)), "b3": np.zeros(10),
    }


def count_params(width: int) -> int:
    return 64 * width + width + width * width + width + width * 10 + 10


def forward(params: dict, X: np.ndarray):
    """Returns class probabilities, their logarithms and the cache that backward() needs."""
    z1 = X @ params["W1"] + params["b1"]
    a1 = np.maximum(z1, 0.0)
    z2 = a1 @ params["W2"] + params["b2"]
    a2 = np.maximum(z2, 0.0)
    z3 = a2 @ params["W3"] + params["b3"]
    # Stable log-softmax: subtracting the row maximum keeps exp() from overflowing
    shifted = z3 - z3.max(axis=1, keepdims=True)
    log_p = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return np.exp(log_p), log_p, (X, z1, a1, z2, a2)


def cross_entropy(log_p: np.ndarray, Y: np.ndarray) -> float:
    """Mean over the batch of -log p(correct class)."""
    return float(-(Y * log_p).sum(axis=1).mean())


def backward(params: dict, cache: tuple, p: np.ndarray, Y: np.ndarray) -> dict:
    """Gradients of the mean cross-entropy, with the same keys and shapes as params."""
    X, z1, a1, z2, a2 = cache
    n = X.shape[0]
    dz3 = (p - Y) / n                          # softmax + cross-entropy w.r.t. the logits
    dW3, db3 = a2.T @ dz3, dz3.sum(axis=0)
    dz2 = (dz3 @ params["W3"].T) * (z2 > 0)    # ReLU passes the gradient only where z2 > 0
    dW2, db2 = a1.T @ dz2, dz2.sum(axis=0)
    dz1 = (dz2 @ params["W2"].T) * (z1 > 0)
    dW1, db1 = X.T @ dz1, dz1.sum(axis=0)      # no gradient w.r.t. X: the input is not trained
    return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    X_train, X_test, y_train, y_test, Y_train, Y_test = load_data()
    lines = [f"train {X_train.shape}, test {X_test.shape}, one-hot train {Y_train.shape}"]
    for width in WIDTHS:
        set_seeds()
        params = init_params(width)
        p, log_p, cache = forward(params, X_train)
        grads = backward(params, cache, p, Y_train)
        row_err = np.abs(p.sum(axis=1) - 1).max()
        shapes_ok = all(grads[k].shape == params[k].shape for k in params)
        lines.append(
            f"W={width}: {count_params(width)} parameters; output shape {p.shape}; "
            f"max |row sum - 1| = {row_err:.1e} ({'ok' if row_err < 1e-6 else 'FAIL'}, limit 1e-6); "
            f"untrained loss {cross_entropy(log_p, Y_train):.4f} (ln 10 = {np.log(10):.4f}); "
            f"gradient shapes match parameters: {shapes_ok}")
    text = "\n".join(lines)
    print(text)
    (RESULTS / "sanity.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
