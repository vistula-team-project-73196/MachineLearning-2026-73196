"""Lab 2, item 6: mini-batch SGD (batch 32, 50 epochs) for every lr in [0.001, 0.01, 0.1]
and width in [16, 64]. Every run starts from a fresh initialisation with the same seed and
reshuffles the training set each epoch. Plain SGD, no momentum.

The grid runs twice: with std 0.1 (the reading of N(0, 0.01) used for all results) and,
as a control, with std 0.01 (the literal reading).

Writes to lab02/results/:
  training_log.csv          per-epoch train loss, test loss and test accuracy of every run
  accuracy.csv              final test accuracy of every run
  loss_curves.png           train loss curves for std 0.1
  loss_curves_std0.01.png   the same for the std 0.01 control
"""
import csv

import matplotlib

matplotlib.use("Agg")  # write files only, never open a window
import matplotlib.pyplot as plt
import numpy as np

from nn import (INIT_STD, LITERAL_STD, RESULTS, WIDTHS, backward, cross_entropy, forward,
                init_params, load_data, set_seeds)

LRS = (0.001, 0.01, 0.1)
EPOCHS = 50
BATCH = 32
COLORS = {0.001: "#2a78d6", 0.01: "#eb6834", 0.1: "#1baf7a"}
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def train_run(width: int, lr: float, std: float, data) -> list:
    """Returns one (epoch, train_loss, test_loss, test_acc) tuple per epoch."""
    X_train, X_test, y_train, y_test, Y_train, Y_test = data
    set_seeds()
    params = init_params(width, std)
    n = len(X_train)
    log = []
    for epoch in range(1, EPOCHS + 1):
        order = np.random.permutation(n)
        loss_sum = 0.0
        for start in range(0, n, BATCH):  # the last batch is smaller; the loss is a mean anyway
            idx = order[start:start + BATCH]
            p, log_p, cache = forward(params, X_train[idx])
            loss_sum += cross_entropy(log_p, Y_train[idx]) * len(idx)
            grads = backward(params, cache, p, Y_train[idx])
            for key in params:
                params[key] -= lr * grads[key]
        p_test, log_p_test, _ = forward(params, X_test)
        test_acc = float((p_test.argmax(axis=1) == y_test).mean())
        log.append((epoch, loss_sum / n, cross_entropy(log_p_test, Y_test), test_acc))
    return log


def plot_curves(logs: dict, std: float, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, facecolor=SURFACE)
    for ax, width in zip(axes, WIDTHS):
        ax.set_facecolor(SURFACE)
        for lr in LRS:
            epochs = [row[0] for row in logs[(width, lr)]]
            losses = [row[1] for row in logs[(width, lr)]]
            ax.plot(epochs, losses, color=COLORS[lr], linewidth=1.8, label=f"lr = {lr:g}")
        # Direct labels at the line ends; lines that end within 3% of each other share one label
        groups = []
        for loss, lr in sorted((logs[(width, lr)][-1][1], lr) for lr in LRS):
            if groups and loss / groups[-1][0][0] < 1.03:
                groups[-1].append((loss, lr))
            else:
                groups.append([(loss, lr)])
        for group in groups:
            ax.annotate("lr " + " / ".join(f"{lr:g}" for _, lr in group), (EPOCHS, group[0][0]),
                        xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
        ax.set_yscale("log")
        ax.set_title(f"W = {width}", color=INK, loc="left")
        ax.set_xlabel("Epoch", color=INK_2)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=MUTED, labelcolor=INK_2)
        ax.set_xlim(0, EPOCHS + 12)  # room for the end labels
        ax.set_xticks(range(0, EPOCHS + 1, 10))
    axes[0].set_ylabel("Mean train cross-entropy (log scale)", color=INK_2)
    axes[0].legend(frameon=False, labelcolor=INK_2, loc="lower left")
    fig.suptitle(f"Training loss, SGD batch 32, init std {std:g}", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    data = load_data()
    log_rows, acc_rows = [], []
    for std, png in ((INIT_STD, "loss_curves.png"), (LITERAL_STD, "loss_curves_std0.01.png")):
        logs = {}
        for width in WIDTHS:
            for lr in LRS:
                logs[(width, lr)] = train_run(width, lr, std, data)
                for epoch, train_loss, test_loss, test_acc in logs[(width, lr)]:
                    log_rows.append([std, width, lr, epoch, f"{train_loss:.4f}", f"{test_loss:.4f}", f"{test_acc:.4f}"])
                final = logs[(width, lr)][-1]
                acc_rows.append([std, width, lr, f"{final[3]:.4f}", f"{final[1]:.4f}"])
                print(f"std {std:g}  W={width:2d}  lr={lr:<5g}  final train loss {final[1]:.4f}  "
                      f"test accuracy {final[3]:.4f}")
        plot_curves(logs, std, RESULTS / png)

    with open(RESULTS / "training_log.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["init_std", "width", "lr", "epoch", "train_loss", "test_loss", "test_acc"])
        writer.writerows(log_rows)
    with open(RESULTS / "accuracy.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["init_std", "width", "lr", "test_accuracy", "final_train_loss"])
        writer.writerows(acc_rows)


if __name__ == "__main__":
    main()
