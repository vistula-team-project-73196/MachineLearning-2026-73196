"""Lab 10: drift detection over the request log, alerting, and the retraining policy.

    python monitoring.py [--window 500] [--log ../logs/requests.jsonl]

The monitored feature is the mean intensity (0..1) of every input image, which the service writes
into each log line. The last `window` requests are compared with the same feature of 10,000
training images (data/reference.npz) by the two-sample KS test and by PSI. An alert is raised
when p < 0.01 or PSI > 0.2; it goes to logs/alerts.jsonl and every check to logs/drift.jsonl.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

LAB = Path(__file__).resolve().parents[1]
REFERENCE = LAB / "data" / "reference.npz"
LOGS = LAB / "logs"

KS_P_ALERT = 0.01
PSI_ALERT = 0.2
PSI_BINS = 10
ALERT_DAYS = 3            # retrain after this many consecutive days with a drift alert
ACCURACY_DROP = 0.05      # ... or when labelled accuracy falls more than 5 points below the baseline


def reference_feature() -> np.ndarray:
    return np.load(REFERENCE)["input_mean"]


def psi(reference: np.ndarray, recent: np.ndarray, bins: int = PSI_BINS) -> float:
    """Population Stability Index over bins with equal reference mass (deciles of the reference)."""
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    expected = np.histogram(reference, edges)[0] / len(reference)
    actual = np.histogram(recent, edges)[0] / len(recent)
    expected = np.clip(expected, 1e-6, None)
    actual = np.clip(actual, 1e-6, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def drift_check(recent: np.ndarray, reference: np.ndarray | None = None) -> dict:
    reference = reference_feature() if reference is None else reference
    ks = ks_2samp(reference, recent)
    value = psi(reference, recent)
    reasons = []
    if ks.pvalue < KS_P_ALERT:
        reasons.append(f"KS p={ks.pvalue:.2e} < {KS_P_ALERT}")
    if value > PSI_ALERT:
        reasons.append(f"PSI={value:.3f} > {PSI_ALERT}")
    return {
        "n_recent": int(len(recent)),
        "n_reference": int(len(reference)),
        "recent_mean": float(np.mean(recent)),
        "reference_mean": float(np.mean(reference)),
        "ks_statistic": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue),
        "psi": value,
        "alert": bool(reasons),
        "reasons": reasons,
    }


def read_log(path: Path, window: int) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return [json.loads(line) for line in lines[-window:] if line.strip()]


def check_log(log_path: Path, window: int, logs: Path = LOGS, label: str = "") -> dict:
    """Run one drift check on the last `window` requests and write it to the monitoring logs."""
    records = read_log(log_path, window)
    if len(records) < 50:
        raise SystemExit(f"{log_path} has {len(records)} requests, a drift check needs at least 50")
    result = drift_check(np.array([r["input_mean"] for r in records]))
    result = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "label": label,
              "first_request": records[0]["time"], "last_request": records[-1]["time"], **result}
    logs.mkdir(parents=True, exist_ok=True)
    with open(logs / "drift.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")
    if result["alert"]:
        alert = {"time": result["time"], "level": "ALERT", "type": "input_drift", "label": label,
                 "message": "input distribution drifted: " + "; ".join(result["reasons"]),
                 "ks_pvalue": result["ks_pvalue"], "psi": result["psi"], "window": result["n_recent"]}
        with open(logs / "alerts.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(alert) + "\n")
        print(f"ALERT {alert['message']}")
    else:
        print(f"ok: KS p={result['ks_pvalue']:.3f}, PSI={result['psi']:.3f}")
    return result


def retraining_decision(daily_alerts: list[bool], baseline_accuracy: float | None = None,
                        recent_accuracy: float | None = None) -> dict:
    """Retraining trigger policy.

    Retrain when the drift alert fired on each of the last ALERT_DAYS days, or when accuracy on a
    labelled sample of recent traffic is more than ACCURACY_DROP below the accuracy at deployment.
    One alert day alone does not retrain: a single odd batch of clients should not start a run.
    """
    streak = 0
    for fired in reversed(daily_alerts):
        if not fired:
            break
        streak += 1
    reasons = []
    if streak >= ALERT_DAYS:
        reasons.append(f"drift alert on {streak} consecutive days")
    if baseline_accuracy is not None and recent_accuracy is not None \
            and baseline_accuracy - recent_accuracy > ACCURACY_DROP:
        reasons.append(f"accuracy {recent_accuracy:.4f} is {100 * (baseline_accuracy - recent_accuracy):.1f} "
                       f"points below {baseline_accuracy:.4f}")
    return {"retrain": bool(reasons), "alert_streak_days": streak, "reasons": reasons}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log", type=Path, default=LOGS / "requests.jsonl")
    parser.add_argument("--window", type=int, default=500)
    args = parser.parse_args()
    check_log(args.log, args.window)


if __name__ == "__main__":
    main()
