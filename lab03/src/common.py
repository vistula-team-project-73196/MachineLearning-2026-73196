"""Shared code for Lab 3: paths, seeds, Fashion-MNIST data and the three models.

cost.py, train.py and plots.py import from here. Running this file directly
prints the parameter count of every model as a quick sanity check.
"""
import csv
import random
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

LAB_DIR = Path(__file__).resolve().parents[1]
RESULTS = LAB_DIR / "results"
DATA = LAB_DIR.parent / "data"

SEED = 42
BATCH_SIZE = 128
MEAN, STD = (0.2860,), (0.3530,)


def set_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_datasets():
    """Official 60k train split into 55k train / 5k validation, official 10k test."""
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    full_train = datasets.FashionMNIST(root=str(DATA), train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(root=str(DATA), train=False, download=True, transform=tf)
    train, val = random_split(full_train, [55_000, 5_000],
                              generator=torch.Generator().manual_seed(SEED))
    return train, val, test


def make_loader(dataset, shuffle: bool = False) -> DataLoader:
    # A freshly seeded generator gives every model the same batch order.
    generator = torch.Generator().manual_seed(SEED) if shuffle else None
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, generator=generator)


class MLP(nn.Sequential):
    """Flatten 784 -> Linear 256 -> ReLU -> Linear 128 -> ReLU -> Linear 10."""

    def __init__(self):
        super().__init__(OrderedDict([
            ("flatten", nn.Flatten()),
            ("fc1", nn.Linear(784, 256)), ("relu1", nn.ReLU()),
            ("fc2", nn.Linear(256, 128)), ("relu2", nn.ReLU()),
            ("fc3", nn.Linear(128, 10)),
        ]))


class CNN(nn.Sequential):
    """Conv(1->16) -> ReLU -> MaxPool2 -> Conv(16->32) -> ReLU -> MaxPool2 -> Flatten -> Linear(32*7*7 -> 10)."""

    def __init__(self):
        super().__init__(OrderedDict([
            ("conv1", nn.Conv2d(1, 16, 3, padding=1)), ("relu1", nn.ReLU()), ("pool1", nn.MaxPool2d(2)),
            ("conv2", nn.Conv2d(16, 32, 3, padding=1)), ("relu2", nn.ReLU()), ("pool2", nn.MaxPool2d(2)),
            ("flatten", nn.Flatten()),
            ("fc", nn.Linear(32 * 7 * 7, 10)),
        ]))


class AttentionNet(nn.Module):
    """28x28 image -> 16 patches of 7x7 -> Linear 49->64 -> 2 Transformer encoder layers
    (d_model=64, nhead=4, dim_feedforward=128) -> mean pool over patches -> Linear 64->10."""

    def __init__(self, patch: int = 7, d_model: int = 64, nhead: int = 4,
                 dim_feedforward: int = 128, num_layers: int = 2):
        super().__init__()
        self.patch = patch
        self.embed = nn.Linear(patch * patch, d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, 10)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        # (B, 1, 28, 28) -> (B, 1, 4, 4, 7, 7) -> (B, 16, 49), patches in row-major order
        p = self.patch
        patches = x.unfold(2, p, p).unfold(3, p, p)
        return patches.reshape(x.shape[0], -1, p * p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(self.patchify(x))  # (B, 16, 64)
        tokens = self.encoder(tokens)
        return self.head(tokens.mean(dim=1))


MODELS = {"MLP": MLP, "CNN": CNN, "Attention": AttentionNet}


def build_model(name: str) -> nn.Module:
    """Fresh model with seeded initialisation, independent of the order models are built in."""
    set_seeds()
    return MODELS[name]()


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def write_csv(path: Path, header: list, rows: list) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


if __name__ == "__main__":
    for model_name in MODELS:
        print(f"{model_name:10s} {count_params(build_model(model_name)):>8,d} parameters")
