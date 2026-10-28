"""Lab 3, item 5: test accuracy against parameter count and against inference latency.

Reads results/accuracy.csv (train.py) and results/latency.csv (cost.py), so run those first.
Writes results/acc_vs_params.png and results/acc_vs_latency.png.
"""
import csv

import matplotlib

matplotlib.use("Agg")  # write files only, never open a window
import matplotlib.pyplot as plt

from common import MODELS, RESULTS, build_model, count_params

COLORS = {"MLP": "#2a78d6", "CNN": "#eb6834", "Attention": "#1baf7a"}
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def read_rows(filename: str) -> list:
    with open(RESULTS / filename, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def style_axes(ax, xlabel: str, ylabel: str = "") -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK_2)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.margins(x=0.3, y=0.3)


def plot_points(ax, xs: dict, ys: dict, labels: dict) -> None:
    """One dot per model with a direct label; the right-most label goes to the left of its dot."""
    right_most = max(xs, key=xs.get)
    for name in MODELS:
        ax.scatter(xs[name], ys[name], s=80, color=COLORS[name], edgecolors=SURFACE,
                   linewidths=1.5, label=name, zorder=3)
        to_left = name == right_most
        ax.annotate(labels[name], (xs[name], ys[name]), xytext=(-9 if to_left else 9, 0),
                    textcoords="offset points", ha="right" if to_left else "left", va="center",
                    color=INK, fontsize=9)


def main() -> None:
    acc = {row["model"]: 100 * float(row["test_accuracy"]) for row in read_rows("accuracy.csv")}
    latency = {(row["model"], int(row["batch_size"])): float(row["median_ms"])
               for row in read_rows("latency.csv")}
    params = {name: count_params(build_model(name)) for name in MODELS}

    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor=SURFACE)
    plot_points(ax, params, acc, {n: f"{n}: {params[n]:,} params, {acc[n]:.2f}%" for n in MODELS})
    ax.set_xscale("log")
    style_axes(ax, "Parameters (log scale)", "Test accuracy, %")
    ax.set_title("Fashion-MNIST: test accuracy vs parameters", color=INK, loc="left")
    ax.legend(frameon=False, labelcolor=INK_2, loc="best")
    fig.tight_layout()
    fig.savefig(RESULTS / "acc_vs_params.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True, facecolor=SURFACE)
    for ax, batch in zip(axes, (1, 128)):
        xs = {name: latency[(name, batch)] for name in MODELS}
        plot_points(ax, xs, acc, {n: f"{n}: {xs[n]:.2f} ms" for n in MODELS})
        style_axes(ax, f"Median inference latency per batch, ms (batch {batch})",
                   "Test accuracy, %" if batch == 1 else "")
        ax.set_xlim(left=0)  # latency starts at zero; the margin must not push the axis negative
        ax.set_title(f"Batch {batch}", color=INK, loc="left")
    axes[0].legend(frameon=False, labelcolor=INK_2, loc="best")
    fig.suptitle("Fashion-MNIST: test accuracy vs inference latency (CPU)", color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(RESULTS / "acc_vs_latency.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    print(f"Saved {RESULTS / 'acc_vs_params.png'}")
    print(f"Saved {RESULTS / 'acc_vs_latency.png'}")


if __name__ == "__main__":
    main()
