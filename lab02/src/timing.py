"""Lab 2, item 7: forward and backward passes timed separately, median of 100 runs after one warm-up.

Both widths, on a training-size batch (32 rows) and on the whole training set (1257 rows).
The FLOP-based prediction of backward / forward counts only the matrix products, per row:
forward 64W + W^2 + 10W multiply-adds, backward 2W^2 + 20W + 64W (two products per layer,
except the first layer, whose input needs no gradient).

Writes results/timing.csv and results/hardware.txt.
"""
import csv
import os
import platform
import statistics
import time

import numpy as np

from nn import RESULTS, WIDTHS, backward, forward, init_params, load_data, set_seeds

RUNS = 100


def time_passes(params: dict, X: np.ndarray, Y: np.ndarray):
    """Median forward and backward time in ms; both intervals come from the same pass."""
    p, _, cache = forward(params, X)
    backward(params, cache, p, Y)  # warm-up
    fwd, bwd = [], []
    for _ in range(RUNS):
        t0 = time.perf_counter()
        p, _, cache = forward(params, X)
        t1 = time.perf_counter()
        backward(params, cache, p, Y)
        t2 = time.perf_counter()
        fwd.append(t1 - t0)
        bwd.append(t2 - t1)
    return statistics.median(fwd) * 1000, statistics.median(bwd) * 1000


def predicted_ratio(width: int) -> float:
    return (2 * width * width + 84 * width) / (width * width + 74 * width)


def hardware_info() -> str:
    try:
        import cpuinfo  # py-cpuinfo, installed with the course stack
        cpu = cpuinfo.get_cpu_info()["brand_raw"]
    except ImportError:
        cpu = platform.processor()
    return "\n".join([
        f"CPU: {cpu}",
        f"Logical cores: {os.cpu_count()}",
        f"OS: {platform.platform()}",
        f"Python {platform.python_version()}, numpy {np.__version__}",
    ])


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    X_train, _, _, _, Y_train, _ = load_data()
    rows = []
    for width in WIDTHS:
        set_seeds()
        params = init_params(width)
        for batch in (32, len(X_train)):
            fwd_ms, bwd_ms = time_passes(params, X_train[:batch], Y_train[:batch])
            rows.append([width, batch, f"{fwd_ms:.4f}", f"{bwd_ms:.4f}", f"{bwd_ms / fwd_ms:.2f}",
                         f"{predicted_ratio(width):.2f}"])
            print(f"W={width:2d} batch {batch:4d}: forward {fwd_ms:.4f} ms, backward {bwd_ms:.4f} ms, "
                  f"backward/forward {bwd_ms / fwd_ms:.2f} (FLOP prediction {predicted_ratio(width):.2f})")
    with open(RESULTS / "timing.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["width", "batch_size", "forward_ms", "backward_ms", "backward_over_forward",
                         "flop_prediction"])
        writer.writerows(rows)
    hardware = hardware_info()
    (RESULTS / "hardware.txt").write_text(hardware + "\n", encoding="utf-8")
    print(hardware)


if __name__ == "__main__":
    main()
