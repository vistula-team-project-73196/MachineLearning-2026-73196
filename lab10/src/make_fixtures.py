"""Lab 10, item 1: select the final model artifact and freeze the data the tests use.

    python make_fixtures.py

Run once on the course machine (needs lab08/runs/baseline.onnx, lab08/results/onnx.csv and the
Fashion-MNIST files in ../data). Writes:
  model/model.onnx      the deployed model (copy of the Lab 8 ONNX export of the float baseline)
  model/model.json      where it came from, its Lab 8 accuracy and the regression threshold
  data/test_1000.npz    the first 1000 test images (uint8) and labels: the regression set
  data/reference.npz    mean intensity of 10,000 training images: the drift reference
Everything the service, the tests and CI need is then inside lab10; torch is not needed after this.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
MLSYS = LAB.parent
LAB8 = MLSYS / "lab08"
SOURCE_MODEL = LAB8 / "runs" / "baseline.onnx"
SEED = 42


def read_idx(path: Path) -> np.ndarray:
    """An uncompressed MNIST-format file (the raw files torchvision downloads)."""
    data = path.read_bytes()
    dims = data[3]
    shape = [int.from_bytes(data[4 + 4 * i:8 + 4 * i], "big") for i in range(dims)]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * dims).reshape(shape)


def main() -> None:
    raw = MLSYS / "data" / "FashionMNIST" / "raw"
    (LAB / "model").mkdir(exist_ok=True)
    (LAB / "data").mkdir(exist_ok=True)

    shutil.copyfile(SOURCE_MODEL, LAB / "model" / "model.onnx")
    with open(LAB8 / "results" / "onnx.csv", encoding="utf-8") as f:
        row = next(r for r in csv.DictReader(f) if r["variant"] == "baseline")
    lab8_accuracy = round(float(row["onnxruntime_accuracy"]), 4)

    test_images = read_idx(raw / "t10k-images-idx3-ubyte")
    test_labels = read_idx(raw / "t10k-labels-idx1-ubyte")
    np.savez_compressed(LAB / "data" / "test_1000.npz", images=test_images[:1000], labels=test_labels[:1000])

    train_images = read_idx(raw / "train-images-idx3-ubyte")
    pick = np.random.default_rng(SEED).choice(len(train_images), 10_000, replace=False)
    means = (train_images[pick].astype(np.float32) / 255.0).mean(axis=(1, 2))
    np.savez_compressed(LAB / "data" / "reference.npz", input_mean=means.astype(np.float32))

    card = {
        "model": "model.onnx",
        "source": "lab08/runs/baseline.onnx: ONNX export (opset 17) of the Lab 7 float baseline CNN",
        "sha256": hashlib.sha256((LAB / "model" / "model.onnx").read_bytes()).hexdigest(),
        "parameters": 1000690,
        "input": {"name": "input", "shape": ["batch", 1, 28, 28], "dtype": "float32",
                  "normalisation": "(pixel / 255 - 0.2860) / 0.3530"},
        "output": {"name": "logits", "shape": ["batch", 10], "meaning": "logits; the service returns softmax probabilities"},
        "lab8_test_accuracy": lab8_accuracy,
        "lab8_test_images": 10000,
        "regression_threshold": round(lab8_accuracy - 0.02, 4),
        "regression_set": "data/test_1000.npz: test images 0..999 of Fashion-MNIST",
        "drift_reference": f"data/reference.npz: mean intensity of 10,000 training images (seed {SEED})",
    }
    (LAB / "model" / "model.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(card, indent=2))


if __name__ == "__main__":
    main()
