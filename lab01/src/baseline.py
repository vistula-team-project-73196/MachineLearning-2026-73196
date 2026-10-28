"""Lab 1, item 2: logistic regression and random forest baselines on Breast Cancer Wisconsin.

70/30 stratified split with random_state=42, as the manual requires.
Writes lab01/results/baseline_accuracy.csv (test accuracy, 4 decimals).
measure.py imports load_split() and make_models() from here, so both use the same data and models.
"""
import csv
import random
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

SEED = 42
RESULTS = Path(__file__).resolve().parents[1] / "results"


def set_seeds(seed: int = SEED) -> None:
    # torch is not used in Lab 1, so only Python and NumPy are seeded
    random.seed(seed)
    np.random.seed(seed)


def load_split():
    """Returns X_train, X_test, y_train, y_test (398 / 171 samples)."""
    X, y = load_breast_cancer(return_X_y=True)
    return train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)


def make_models() -> dict:
    return {
        "logreg": LogisticRegression(max_iter=1000, random_state=SEED),
        "rf": RandomForestClassifier(n_estimators=100, random_state=SEED),
    }


def main() -> None:
    set_seeds()
    X_train, X_test, y_train, y_test = load_split()
    rows = []
    for name, model in make_models().items():
        model.fit(X_train, y_train)
        acc = model.score(X_test, y_test)
        print(f"{name}: test accuracy {acc:.4f}")
        rows.append([name, f"{acc:.4f}"])

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "baseline_accuracy.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "test_accuracy"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
