"""Lab 3, item 4: train MLP, CNN and Attention for 5 epochs (Adam, lr 1e-3, batch 128).

Writes to lab03/results/:
  training_log.csv  per-epoch train/validation loss and accuracy, epoch time
  accuracy.csv      test accuracy after the last epoch and training time per model
"""
import time

import torch
from torch import nn

from common import MODELS, RESULTS, build_model, get_datasets, make_loader, set_seeds, write_csv

EPOCHS = 5
LR = 1e-3


def run_epoch(model: nn.Module, loader, loss_fn, optimizer=None):
    """One pass over the loader, training when an optimizer is given. Returns (mean loss, accuracy)."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += labels.size(0)
    return total_loss / seen, correct / seen


def main() -> None:
    set_seeds()
    RESULTS.mkdir(exist_ok=True)
    train_set, val_set, test_set = get_datasets()
    val_loader, test_loader = make_loader(val_set), make_loader(test_set)
    loss_fn = nn.CrossEntropyLoss()
    log_rows, acc_rows = [], []

    for name in MODELS:
        model = build_model(name)
        train_loader = make_loader(train_set, shuffle=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        train_time = 0.0
        for epoch in range(1, EPOCHS + 1):
            start = time.perf_counter()
            train_loss, train_acc = run_epoch(model, train_loader, loss_fn, optimizer)
            epoch_time = time.perf_counter() - start
            train_time += epoch_time
            val_loss, val_acc = run_epoch(model, val_loader, loss_fn)
            log_rows.append([name, epoch, f"{train_loss:.4f}", f"{train_acc:.4f}",
                             f"{val_loss:.4f}", f"{val_acc:.4f}", f"{epoch_time:.1f}"])
            print(f"{name:9s} epoch {epoch}: train loss {train_loss:.4f} acc {train_acc:.4f} | "
                  f"val loss {val_loss:.4f} acc {val_acc:.4f} | {epoch_time:.1f} s")
        test_loss, test_acc = run_epoch(model, test_loader, loss_fn)
        acc_rows.append([name, f"{test_acc:.4f}", f"{test_loss:.4f}", f"{train_time:.1f}"])
        print(f"{name:9s} TEST accuracy {test_acc:.4f}, loss {test_loss:.4f}, "
              f"training time {train_time:.1f} s\n")

    write_csv(RESULTS / "training_log.csv",
              ["model", "epoch", "train_loss", "train_acc", "val_loss", "val_acc", "epoch_time_s"], log_rows)
    write_csv(RESULTS / "accuracy.csv", ["model", "test_accuracy", "test_loss", "train_time_s"], acc_rows)


if __name__ == "__main__":
    main()
