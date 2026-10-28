"""Lab 1, item 4: which deployment tier each model fits, using the manual's exact budgets.

Reads results/measurements.csv (run measure.py first) and writes results/budget_fit.csv.
A model fits a tier when its inference latency, model size and memory are all within the
tier's limits. Memory is checked two ways:
  process     the measured peak RSS of the Python process during inference
              (interpreter + numpy + scikit-learn + model)
  model only  the model's own footprint, taken as its serialized size, as if it were
              exported (e.g. to ONNX or plain coefficients) instead of shipped with CPython
The manual's MB and KB are read as MiB and KiB, the units memory_profiler reports.
"""
import csv
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"

# tier: (memory limit MiB, latency limit ms, model size limit MiB).
# Cloud only promises at least 1 GB, so it has no upper memory limit.
BUDGETS = {
    "Cloud": (float("inf"), 100, 500),
    "Edge": (1024, 50, 50),
    "Mobile": (256, 20, 10),
    "TinyML": (256 / 1024, 10, 100 / 1024),
}


def yes_no(ok: bool) -> str:
    return "yes" if ok else "no"


def main() -> None:
    with open(RESULTS / "measurements.csv", newline="", encoding="utf-8") as f:
        measurements = list(csv.DictReader(f))

    rows = []
    for m in measurements:
        latency = float(m["infer_latency_median_ms"])
        size_mib = int(m["model_size_bytes"]) / 2 ** 20
        process_mib = float(m["peak_mem_infer_mib"])
        for tier, (mem_limit, latency_limit, size_limit) in BUDGETS.items():
            latency_ok = latency <= latency_limit
            size_ok = size_mib <= size_limit
            process_ok = process_mib <= mem_limit
            model_ok = size_mib <= mem_limit
            rows.append([m["model"], tier, yes_no(latency_ok), yes_no(size_ok),
                         yes_no(process_ok), yes_no(latency_ok and size_ok and process_ok),
                         yes_no(model_ok), yes_no(latency_ok and size_ok and model_ok)])

    header = ["model", "tier", "latency_ok", "size_ok", "memory_ok_process", "fits_process",
              "memory_ok_model_only", "fits_model_only"]
    with open(RESULTS / "budget_fit.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    widths = [max(len(str(v)) for v in col) for col in zip(header, *rows)]
    for row in [header, *rows]:
        print("  ".join(str(v).ljust(w) for v, w in zip(row, widths)))


if __name__ == "__main__":
    main()
