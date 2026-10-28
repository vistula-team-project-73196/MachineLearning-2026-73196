"""Lab 3, item 3: parameters, FLOPs by hand vs thop, inference latency.

Writes to lab03/results/:
  torchinfo_<model>.txt  torchinfo.summary layer table
  params.csv             parameter count per model (torchinfo, cross-checked with numel)
  flops_layers.csv       per-layer forward FLOPs by hand (Ch. 4 formulas) next to thop
  flops_totals.csv       per-model totals and the hand/thop ratio
  latency.csv            median inference latency, batch 1 (100 runs) and batch 128 (20 runs)
  hardware.txt           CPU and thread count the latency was measured on

Hand FLOPs are for one image and count one multiply-accumulate as 2 FLOPs. Only
matmul/conv work is counted: bias adds, ReLU, pooling, softmax, LayerNorm and
residual adds are left out. thop reports MACs (one multiply-accumulate = 1), so for
a layer it fully understands hand FLOPs = 2 x thop.
"""
import os
import platform
import statistics
import time

import torch
from thop import profile
from torch import nn
from torchinfo import summary

from common import MODELS, RESULTS, build_model, count_params, get_datasets, set_seeds, write_csv

SEQ, D_MODEL, D_FF = 16, 64, 128  # attention model: 16 patches, width 64, feed-forward 128
LATENCY_RUNS = {1: 100, 128: 20}  # batch size -> timed runs after one warm-up


def params_table() -> list:
    rows = []
    for name in MODELS:
        model = build_model(name)
        # Train mode makes the Transformer layers run their regular (non-fused) path,
        # so every sub-layer shows up in the table. Parameter totals do not depend on it.
        stats = summary(model, input_size=(1, 1, 28, 28), mode="train", depth=4, verbose=0,
                        col_names=("input_size", "output_size", "num_params"),
                        row_settings=("var_names",))
        (RESULTS / f"torchinfo_{name.lower()}.txt").write_text(str(stats) + "\n", encoding="utf-8")
        rows.append([name, stats.total_params, stats.trainable_params, count_params(model)])
    return rows


def hand_flops() -> list:
    """Per-layer forward FLOPs for one image: (model, layer, type, formula, flops)."""
    rows = []

    def linear(model, layer, n_in, n_out, tokens=1):
        formula = f"2*{n_in}*{n_out}" if tokens == 1 else f"2*{tokens}*{n_in}*{n_out}"
        rows.append((model, layer, "Linear", formula, 2 * tokens * n_in * n_out))

    def conv(model, layer, k, c_in, c_out, h_out, w_out):
        rows.append((model, layer, "Conv2d", f"2*{k}*{k}*{c_in}*{c_out}*{h_out}*{w_out}",
                     2 * k * k * c_in * c_out * h_out * w_out))

    linear("MLP", "fc1", 784, 256)
    linear("MLP", "fc2", 256, 128)
    linear("MLP", "fc3", 128, 10)

    conv("CNN", "conv1", 3, 1, 16, 28, 28)
    conv("CNN", "conv2", 3, 16, 32, 14, 14)
    linear("CNN", "fc", 32 * 7 * 7, 10)

    s, d, ff = SEQ, D_MODEL, D_FF
    linear("Attention", "embed", 7 * 7, d, tokens=s)
    for i in range(2):
        layer = f"encoder.layers.{i}"
        # QKV projections + scores Q.K^T + weights.V + output projection
        rows.append(("Attention", f"{layer}.self_attn", "Attention",
                     f"2*{s}*{d}*3*{d} + 2*{s}^2*{d} + 2*{s}^2*{d} + 2*{s}*{d}*{d}",
                     2 * s * d * 3 * d + 2 * s * s * d + 2 * s * s * d + 2 * s * d * d))
        linear("Attention", f"{layer}.linear1", d, ff, tokens=s)
        linear("Attention", f"{layer}.linear2", ff, d, tokens=s)
    linear("Attention", "head", d, 10)
    return rows


def count_mha(module, inputs, output):
    """thop has no rule for nn.MultiheadAttention and silently counts it as 0.
    This rule adds its MACs: QKV projections, scores Q.K^T, weights.V, output projection."""
    query, key = inputs[0], inputs[1]
    batch, q_len, dim = query.shape  # batch_first=True
    k_len = key.shape[1]
    macs = batch * (3 * q_len * dim * dim + 2 * q_len * k_len * dim + q_len * dim * dim)
    module.total_ops += torch.DoubleTensor([macs])


def flatten_info(info: dict, prefix: str = "") -> dict:
    """thop per-layer tree -> {layer path: MACs} for its innermost entries."""
    flat = {}
    for name, (macs, _params, children) in info.items():
        path = prefix + name
        if children:
            flat.update(flatten_info(children, path + "."))
        else:
            flat[path] = macs
    return flat


def thop_layers(model: nn.Module, x: torch.Tensor, fixed: bool = False):
    """Total and per-layer MACs from thop.profile.

    fixed=False: thop as it works out of the box. It switches the model to eval() and runs
                 under no_grad, so PyTorch takes the fused Transformer fast path and thop never
                 sees the encoder sub-layers.
    fixed=True:  fast path disabled, so the sub-layers run as modules, plus a counting rule for
                 nn.MultiheadAttention.
    """
    custom_ops = {nn.MultiheadAttention: count_mha} if fixed else None
    torch.backends.mha.set_fastpath_enabled(not fixed)
    try:
        total, _params, info = profile(model, inputs=(x,), custom_ops=custom_ops,
                                       verbose=False, ret_layer_info=True)
    finally:
        torch.backends.mha.set_fastpath_enabled(True)
    return total, flatten_info(info)


def macs_under(flat: dict, layer: str) -> float:
    """thop MACs of a layer together with everything inside it."""
    return sum(v for k, v in flat.items() if k == layer or k.startswith(layer + "."))


def flops_tables(x: torch.Tensor):
    hand = hand_flops()
    layer_rows, total_rows = [], []
    for name in MODELS:
        model = build_model(name)
        plain_total, plain = thop_layers(model, x)
        fixed_total, fixed = thop_layers(model, x, fixed=True)
        own = {row[1]: row for row in hand if row[0] == name}
        for path, module in model.named_modules():
            if path in own:
                _, _, kind, formula, flops = own[path]
            elif (plain.get(path) or fixed.get(path)) and not any(path.startswith(p + ".") for p in own):
                kind, formula, flops = type(module).__name__, "not in hand count", 0
            else:
                continue
            layer_rows.append([name, path, kind, formula, flops,
                               int(macs_under(plain, path)), int(macs_under(fixed, path))])
        hand_total = sum(row[4] for row in own.values())
        total_rows.append([name, hand_total, int(plain_total), f"{hand_total / plain_total:.2f}",
                           int(fixed_total), f"{hand_total / fixed_total:.2f}"])
    return layer_rows, total_rows


@torch.inference_mode()
def median_latency_ms(model: nn.Module, x: torch.Tensor, runs: int) -> float:
    model.eval()
    model(x)  # warm-up
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        model(x)
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1000


def latency_table(images: torch.Tensor) -> list:
    rows = []
    for name in MODELS:
        model = build_model(name)
        for batch, runs in LATENCY_RUNS.items():
            ms = median_latency_ms(model, images[:batch], runs)
            rows.append([name, batch, runs, f"{ms:.4f}", f"{ms / batch:.5f}"])
    return rows


def hardware_info() -> str:
    try:
        import cpuinfo  # py-cpuinfo, installed with the course stack
        cpu = cpuinfo.get_cpu_info()["brand_raw"]
    except ImportError:
        cpu = platform.processor()
    return "\n".join([
        f"CPU: {cpu}",
        f"Logical cores: {os.cpu_count()}",
        f"PyTorch intra-op threads: {torch.get_num_threads()}",
        f"OS: {platform.platform()}",
        f"Python {platform.python_version()}, torch {torch.__version__}",
    ])


def print_table(header: list, rows: list) -> None:
    widths = [max(len(str(v)) for v in col) for col in zip(header, *rows)]
    for row in [header, *rows]:
        print("  ".join(str(v).ljust(w) for v, w in zip(row, widths)))
    print()


def main() -> None:
    set_seeds()
    RESULTS.mkdir(exist_ok=True)

    header = ["model", "params_torchinfo", "trainable_torchinfo", "params_numel"]
    rows = params_table()
    write_csv(RESULTS / "params.csv", header, rows)
    print_table(header, rows)

    x = torch.randn(1, 1, 28, 28)  # counting needs only the input shape
    layer_rows, total_rows = flops_tables(x)
    header = ["model", "layer", "type", "hand_formula", "hand_flops", "thop_macs", "thop_macs_fixed"]
    write_csv(RESULTS / "flops_layers.csv", header, layer_rows)
    print_table(header, layer_rows)
    header = ["model", "hand_flops", "thop_macs", "hand_over_thop", "thop_macs_fixed", "hand_over_thop_fixed"]
    write_csv(RESULTS / "flops_totals.csv", header, total_rows)
    print_table(header, total_rows)

    test_set = get_datasets()[2]
    images = torch.stack([test_set[i][0] for i in range(max(LATENCY_RUNS))])
    header = ["model", "batch_size", "runs", "median_ms", "median_ms_per_image"]
    rows = latency_table(images)
    write_csv(RESULTS / "latency.csv", header, rows)
    print_table(header, rows)

    hardware = hardware_info()
    (RESULTS / "hardware.txt").write_text(hardware + "\n", encoding="utf-8")
    print(hardware)


if __name__ == "__main__":
    main()
