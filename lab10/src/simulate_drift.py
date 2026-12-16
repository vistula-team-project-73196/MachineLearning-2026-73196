"""Lab 10, item 6: drift simulation through the real service code.

    python simulate_drift.py

Five simulated days of 200 requests each go through the FastAPI app (TestClient, the same
handler and request log as under uvicorn). Days 1-2 send unchanged test images; days 3-5 send
images shifted the way an overexposed camera would (every pixel + SHIFT on the 0..1 scale, then
clipped), which keeps them inside the input schema, so the service accepts them. After every day
the drift check runs on that day's requests and the retraining policy is evaluated.
Rewrites logs/requests.jsonl, logs/drift.jsonl, logs/alerts.jsonl and results/drift.json.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
LOGS = LAB / "logs"
LOG_PATH = LOGS / "requests.jsonl"
DAY_SIZE = 200
DAYS = ["clean", "clean", "shifted", "shifted", "shifted"]
SHIFT = 0.15


def main() -> None:
    LOGS.mkdir(exist_ok=True)
    for name in ("requests.jsonl", "drift.jsonl", "alerts.jsonl"):
        (LOGS / name).unlink(missing_ok=True)
    os.environ["LOG_PATH"] = str(LOG_PATH)

    import service
    from fastapi.testclient import TestClient
    from monitoring import check_log, drift_check, retraining_decision
    from preprocess import normalize

    service.LOG_PATH = LOG_PATH
    data = np.load(LAB / "data" / "test_1000.npz")
    images, labels = data["images"], data["labels"]
    baseline_accuracy = json.loads((LAB / "model" / "model.json").read_text(encoding="utf-8"))["lab8_test_accuracy"]

    days, alerts, sent = [], [], {"clean": [], "shifted": []}
    with TestClient(service.app) as client:
        for day, kind in enumerate(DAYS, 1):
            idx = range((day - 1) * DAY_SIZE, day * DAY_SIZE)
            correct, means = 0, []
            for i in idx:
                raw = images[i].astype(np.float32)
                if kind == "shifted":
                    raw = np.clip(raw + SHIFT * 255, 0, 255)
                answer = client.post("/predict", json={"image": normalize(raw).tolist()})
                assert answer.status_code == 200, answer.text
                correct += answer.json()["class_id"] == int(labels[i])
                means.append(float(raw.mean() / 255))
            sent[kind] += means
            label = f"day {day}: {kind} inputs" + (f" (+{SHIFT} brightness)" if kind == "shifted" else "")
            print(f"{label}: ", end="")
            check = check_log(LOG_PATH, DAY_SIZE, label=label)
            alerts.append(check["alert"])
            accuracy = correct / DAY_SIZE
            decision = retraining_decision(alerts, baseline_accuracy, accuracy)
            days.append({"day": day, "kind": kind, "label": label, "n": DAY_SIZE, "ks_pvalue": check["ks_pvalue"],
                         "psi": check["psi"], "alert": check["alert"], "accuracy": accuracy, "retrain": decision})
            print(f"   accuracy {accuracy:.3f}, retrain: {decision['retrain']} {decision['reasons']}")

    summary = {}
    for kind, label in (("clean", "Unchanged test images"), ("shifted", f"Shifted images (+{SHIFT} brightness)")):
        part = [d for d in days if d["kind"] == kind]
        summary[kind] = {"label": f"{label}, days {part[0]['day']}–{part[-1]['day']}", "n": len(sent[kind]),
                         **drift_check(np.array(sent[kind])),
                         "accuracy": sum(d["accuracy"] for d in part) / len(part)}
    first = next((d["day"] for d in days if d["retrain"]["retrain"]), None)
    result = {"shift": f"+{SHIFT} on every pixel (0..1 scale), clipped at 1", "day_size": DAY_SIZE, "days": days,
              **summary, "baseline_accuracy": baseline_accuracy, "first_retrain_day": first,
              "policy": {"days": [d["alert"] for d in days], "decision": days[-1]["retrain"]}}
    (LAB / "results").mkdir(exist_ok=True)
    (LAB / "results" / "drift.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {LAB / 'results' / 'drift.json'}")


if __name__ == "__main__":
    main()
