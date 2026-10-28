"""Print Python and the version of every library pinned by the Lab Manual.

The output is also saved to lab03/results/versions.txt.
"""
import importlib.metadata as metadata
import platform
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"

PACKAGES = [
    "numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "seaborn",
    "torch", "torchvision", "torchinfo", "thop", "onnx", "onnxruntime",
    "mlflow", "memory-profiler", "psutil", "codecarbon", "fastapi", "uvicorn",
    "pytest", "httpx", "locust", "requests", "pyarrow", "joblib", "tqdm", "setuptools",
]


def main() -> None:
    lines = [f"Python {sys.version}", f"Platform {platform.platform()}"]
    for name in PACKAGES:
        try:
            lines.append(f"{name}=={metadata.version(name)}")
        except metadata.PackageNotFoundError:
            lines.append(f"{name} NOT INSTALLED")
    text = "\n".join(lines)
    print(text)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "versions.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
