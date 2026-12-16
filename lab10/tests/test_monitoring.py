"""Drift detection and the retraining policy."""
import json

import numpy as np

from monitoring import check_log, drift_check, psi, reference_feature, retraining_decision


def test_reference_has_10000_training_images():
    reference = reference_feature()
    assert len(reference) == 10000
    assert 0.2 < reference.mean() < 0.4


def test_no_alert_for_a_sample_of_the_same_distribution():
    reference = reference_feature()
    sample = np.random.default_rng(1).choice(reference, 500, replace=False)
    result = drift_check(sample, reference)
    assert not result["alert"]
    assert result["psi"] < 0.2


def test_alert_for_shifted_inputs():
    reference = reference_feature()
    shifted = np.clip(np.random.default_rng(2).choice(reference, 500) + 0.15, 0, 1)
    result = drift_check(shifted, reference)
    assert result["alert"]
    assert result["ks_pvalue"] < 0.01 and result["psi"] > 0.2


def test_psi_is_zero_for_identical_samples():
    reference = reference_feature()
    assert psi(reference, reference) < 1e-9


def test_check_log_writes_the_alert_to_the_alert_log(tmp_path):
    reference = reference_feature()
    log = tmp_path / "requests.jsonl"
    with open(log, "w", encoding="utf-8") as f:
        for i, value in enumerate(np.clip(reference[:300] + 0.2, 0, 1)):
            f.write(json.dumps({"time": f"t{i}", "input_mean": float(value)}) + "\n")
    result = check_log(log, 300, logs=tmp_path, label="test")
    assert result["alert"]
    alert = json.loads((tmp_path / "alerts.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert alert["level"] == "ALERT" and alert["type"] == "input_drift"


def test_retraining_needs_three_consecutive_alert_days():
    assert not retraining_decision([True, True])["retrain"]
    assert not retraining_decision([True, True, False])["retrain"]
    assert not retraining_decision([True, False, True, True])["retrain"]
    assert retraining_decision([False, True, True, True])["retrain"]


def test_retraining_on_accuracy_drop_above_five_points():
    assert not retraining_decision([], 0.92, 0.875)["retrain"]
    assert retraining_decision([], 0.92, 0.86)["retrain"]
