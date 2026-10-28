"""Lab 2, item 5: numerical gradient check of backward() in nn.py.

For a fixed batch of 32 training samples the analytic gradients come from backward().
Then, for 10 random weights taken from W1, W2 and W3, the numerical slope is the central
difference (L(w + h) - L(w - h)) / 2h with h = 1e-5. The relative error
|analytic - numeric| / max(|analytic|, |numeric|) must be below 1e-6 for at least 9 of 10.
Weights whose analytic gradient is exactly zero (dead ReLU paths) are skipped and redrawn:
they would pass without checking anything.

Writes to lab02/results/:
  gradcheck.csv            both widths, std 0.1 (the initialisation used for every result)
  gradcheck_std0.01.csv    the same for the literal reading of N(0, 0.01), as a control
  gradcheck_summary.csv    passed / checked / skipped and the worst error per run
"""
import csv

import numpy as np

from nn import (INIT_STD, LITERAL_STD, RESULTS, WIDTHS, backward, cross_entropy, forward,
                init_params, load_data, set_seeds)

H = 1e-5
N_WEIGHTS = 10
THRESHOLD = 1e-6
BATCH = 32


def check(width: int, std: float, X: np.ndarray, Y: np.ndarray):
    set_seeds()
    params = init_params(width, std)
    p, _, cache = forward(params, X)
    grads = backward(params, cache, p, Y)

    rows, seen, skipped = [], set(), 0
    while len(rows) < N_WEIGHTS:
        name = ("W1", "W2", "W3")[np.random.randint(3)]
        index = tuple(int(np.random.randint(n)) for n in params[name].shape)
        if (name, index) in seen:
            continue
        seen.add((name, index))
        analytic = grads[name][index]
        if analytic == 0.0:
            skipped += 1
            continue
        original = params[name][index]
        params[name][index] = original + H
        loss_plus = cross_entropy(forward(params, X)[1], Y)
        params[name][index] = original - H
        loss_minus = cross_entropy(forward(params, X)[1], Y)
        params[name][index] = original  # restore before the next weight
        numeric = (loss_plus - loss_minus) / (2 * H)
        rel_error = abs(analytic - numeric) / max(abs(analytic), abs(numeric))
        rows.append([width, name, f"{index[0]},{index[1]}", f"{analytic:.6e}", f"{numeric:.6e}",
                     f"{rel_error:.2e}", "pass" if rel_error < THRESHOLD else "fail"])
    passed = sum(row[-1] == "pass" for row in rows)
    worst = max(float(row[5]) for row in rows)
    return rows, [std, width, N_WEIGHTS, passed, skipped, f"{worst:.2e}"]


def write_csv(path, header, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    X_train, _, _, _, Y_train, _ = load_data()
    X, Y = X_train[:BATCH], Y_train[:BATCH]
    header = ["width", "weight", "index", "analytic", "numeric", "rel_error", "result"]
    summary = []
    for std, filename in ((INIT_STD, "gradcheck.csv"), (LITERAL_STD, "gradcheck_std0.01.csv")):
        rows = []
        for width in WIDTHS:
            run_rows, run_summary = check(width, std, X, Y)
            rows += run_rows
            summary.append(run_summary)
            print(f"std {std}, W={width}: {run_summary[3]}/{N_WEIGHTS} below {THRESHOLD:g} "
                  f"(worst {run_summary[5]}, {run_summary[4]} zero-gradient weights skipped)")
        write_csv(RESULTS / filename, header, rows)
    write_csv(RESULTS / "gradcheck_summary.csv",
              ["init_std", "width", "checked", "passed", "skipped_zero_grad", "worst_rel_error"], summary)


if __name__ == "__main__":
    main()
