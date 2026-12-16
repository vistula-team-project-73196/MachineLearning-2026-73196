"""Lab 10, item 4: offline latency of the deployed model, for comparison with the online numbers.

    python bench_offline.py

Times, in one process and without HTTP, (a) the ONNX Runtime call alone and (b) what the /predict
handler does with a parsed request: schema check, model, softmax. Same thread setting as the
service (ORT_THREADS, default 1). Also copies the Lab 9 latency numbers, if lab09 is next to this
folder, into results/offline.json.
"""
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from preprocess import check_image, normalize, softmax

LAB = Path(__file__).resolve().parents[1]
WARMUP, REPETITIONS = 20, 1000


def timed(call) -> dict:
    for _ in range(WARMUP):
        call()
    times = []
    for _ in range(REPETITIONS):
        start = time.perf_counter()
        call()
        times.append(1000 * (time.perf_counter() - start))
    return {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95)),
            "p99_ms": float(np.percentile(times, 99)), "mean_ms": statistics.fmean(times)}


def main() -> None:
    options = ort.SessionOptions()
    options.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "1"))
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(LAB / "model" / "model.onnx"), options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    image = normalize(np.load(LAB / "data" / "test_1000.npz")["images"][0])
    as_list = image.tolist()
    tensor = image.reshape(1, 1, 28, 28)

    result = {"repetitions": REPETITIONS, "warmup": WARMUP, "ort_threads": options.intra_op_num_threads,
              "model": timed(lambda: session.run(None, {name: tensor})),
              "handler": timed(lambda: softmax(session.run(None, {name: check_image(as_list)})[0]))}
    lab9 = LAB.parent / "lab09" / "results"
    if (lab9 / "latency.json").exists():
        latency = json.loads((lab9 / "latency.json").read_text(encoding="utf-8"))
        train = json.loads((lab9 / "train_summary.json").read_text(encoding="utf-8"))
        result["lab9"] = {k: latency[k] for k in ("p50_ms", "p95_ms", "p99_ms", "threads", "throughput_sps")}
        result["lab9"]["parameters"] = train["parameters"]
    (LAB / "results").mkdir(exist_ok=True)
    (LAB / "results" / "offline.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
