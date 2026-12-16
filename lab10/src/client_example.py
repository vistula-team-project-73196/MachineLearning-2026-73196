"""Lab 10: posts one of the fixed test images to a running service and prints the answer.

    python client_example.py [http://127.0.0.1:8000]
"""
import json
import sys
from pathlib import Path

import httpx
import numpy as np

from preprocess import CLASSES, normalize

LAB = Path(__file__).resolve().parents[1]


def main() -> None:
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    data = np.load(LAB / "data" / "test_1000.npz")
    image, label = data["images"][0], int(data["labels"][0])
    answer = httpx.post(f"{url}/predict", json={"image": normalize(image).tolist()}, timeout=10)
    print(answer.status_code, json.dumps(answer.json(), indent=1))
    print(f"true class: {label} ({CLASSES[label]})")
    bad = httpx.post(f"{url}/predict", json={"image": [[0.0] * 27] * 28}, timeout=10)
    print("a 28x27 image ->", bad.status_code, bad.json())


if __name__ == "__main__":
    main()
