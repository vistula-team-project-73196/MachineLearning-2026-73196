"""Lab 1, item 3: system cost of the two baselines from baseline.py.

For each model: training time (median of 5 runs after 1 warm-up), single-sample
inference latency (median of 100 runs after 1 warm-up), model size on disk
(joblib.dump) and peak memory during training and inference (memory_profiler).

Writes to lab01/results/:
  measurements.csv       one row per model
  model_<name>.joblib    each fitted model (one file per model instead of a single model.joblib)
  hardware.txt           the machine the numbers were measured on
"""
import csv
import os
import platform
import random
import statistics
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import psutil
from memory_profiler import memory_usage
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning

from baseline import load_split, make_models

# baseline.py already shows the logistic regression ConvergenceWarning once;
# repeating it for every timed fit only buries the measurements
warnings.filterwarnings("ignore", category=ConvergenceWarning)

RESULTS = Path(__file__).resolve().parents[1] / "results"
SEED = 42
MIB = 2 ** 20
TRAIN_RUNS, INFER_RUNS = 5, 100


def set_seeds(seed: int = SEED) -> None:
    # torch is deliberately not imported: it would add hundreds of MiB to this process
    # and distort the memory numbers, and Lab 1 has no torch code to seed.
    random.seed(seed)
    np.random.seed(seed)


def median_train_time_s(model, X, y) -> float:
    clone(model).fit(X, y)  # warm-up on a fresh copy
    times = []
    for _ in range(TRAIN_RUNS):
        fresh = clone(model)  # same parameters, not fitted
        start = time.perf_counter()
        fresh.fit(X, y)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def median_latency_ms(model, x_one) -> float:
    model.predict(x_one)  # warm-up
    times = []
    for _ in range(INFER_RUNS):
        start = time.perf_counter()
        model.predict(x_one)
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1000


def peak_mib(func, *args) -> float:
    """Peak resident memory of this whole process (MiB) while func(*args) runs.
    memory_profiler samples it from a watcher process, which on Windows re-imports
    this script; that is why everything that runs sits under the __main__ guard."""
    return memory_usage((func, args), max_usage=True, interval=0.01)


def hardware_info() -> str:
    try:
        import cpuinfo  # py-cpuinfo, installed with the course stack
        cpu = cpuinfo.get_cpu_info()["brand_raw"]
    except ImportError:
        cpu = platform.processor()
    return "\n".join([
        f"CPU: {cpu}",
        f"Logical cores: {os.cpu_count()}",
        f"RAM: {psutil.virtual_memory().total / 2 ** 30:.1f} GiB",
        f"OS: {platform.platform()}",
        f"Python {platform.python_version()}",
    ])


def main() -> None:
    set_seeds()
    RESULTS.mkdir(exist_ok=True)
    # Python + numpy + scikit-learn already loaded, nothing trained yet
    baseline_rss = psutil.Process().memory_info().rss / MIB
    X_train, X_test, y_train, y_test = load_split()
    x_one = X_test[0:1]  # one sample, still 2-D as scikit-learn expects

    rows = []
    for name, model in make_models().items():
        train_s = median_train_time_s(model, X_train, y_train)
        mem_train = peak_mib(clone(model).fit, X_train, y_train)

        model.fit(X_train, y_train)
        latency_ms = median_latency_ms(model, x_one)
        mem_infer = peak_mib(model.predict, x_one)

        path = RESULTS / f"model_{name}.joblib"
        joblib.dump(model, path)
        size = os.path.getsize(path)

        rows.append([name, f"{train_s:.4f}", f"{latency_ms:.4f}", size, f"{size / 1024:.1f}",
                     f"{mem_train:.1f}", f"{mem_infer:.1f}", f"{baseline_rss:.1f}"])
        print(f"{name}: train {train_s:.4f} s, latency {latency_ms:.4f} ms, size {size} B "
              f"({size / 1024:.1f} KB), peak memory train {mem_train:.1f} MiB / "
              f"inference {mem_infer:.1f} MiB (baseline RSS {baseline_rss:.1f} MiB)")

    with open(RESULTS / "measurements.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "train_time_median_s", "infer_latency_median_ms", "model_size_bytes",
                         "model_size_kb", "peak_mem_train_mib", "peak_mem_infer_mib", "baseline_rss_mib"])
        writer.writerows(rows)

    hardware = hardware_info()
    (RESULTS / "hardware.txt").write_text(hardware + "\n", encoding="utf-8")
    print(hardware)


if __name__ == "__main__":
    main()
