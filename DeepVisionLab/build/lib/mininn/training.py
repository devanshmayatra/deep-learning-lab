from contextlib import nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F

from .checkpoint import load_checkpoint, save_checkpoint


def train_one_epoch(model, loader, optimizer, device, label_smoothing=0.0):
    model.train()
    total_loss = 0.0
    total_examples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = F.cross_entropy(logits, labels, label_smoothing=label_smoothing)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_examples += batch_size

    return total_loss / total_examples


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total_examples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total_examples += batch_size

    return {
        "loss": total_loss / total_examples,
        "accuracy": 100 * correct / total_examples,
    }


def fit(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    *,
    epochs,
    run_dir,
    completed_epoch=0,
    resume=False,
    label_smoothing=0.0,
    tensorboard=True,
):
    """Train through the final epoch number and return metrics for this call."""
    run_dir = Path(run_dir)
    last_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"

    if resume:
        if completed_epoch:
            raise ValueError("Choose either completed_epoch or resume=True.")

        completed_epoch, metrics = load_checkpoint(
            last_path, model, optimizer, device, return_metrics=True
        )
        best_accuracy = metrics["best_accuracy"]

        best_checkpoint = torch.load(
            best_path, map_location="cpu", weights_only=True
        )
        best_accuracy = max(best_accuracy, best_checkpoint["metrics"]["accuracy"])
        del best_checkpoint
    else:
        if last_path.exists() or best_path.exists():
            raise FileExistsError("Use resume=True or choose a new run_dir.")
        best_accuracy = float("-inf")

    if completed_epoch < 0 or epochs < 1 or epochs < completed_epoch:
        raise ValueError("epochs must be positive and at least completed_epoch.")

    run_dir.mkdir(parents=True, exist_ok=True)

    log_context = nullcontext()
    if tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        log_context = SummaryWriter(
            log_dir=str(run_dir / "tensorboard"),
            purge_step=completed_epoch + 1 if resume else None,
        )

    history = []
    with log_context as writer:
        if completed_epoch and not resume:
            baseline = evaluate(model, val_loader, device)
            best_accuracy = baseline["accuracy"]
            baseline["best_accuracy"] = best_accuracy
            save_checkpoint(
                best_path, model, epoch=completed_epoch, metrics=baseline
            )
            save_checkpoint(
                last_path, model, optimizer, epoch=completed_epoch, metrics=baseline
            )

            if writer is not None:
                writer.add_scalar("val/loss", baseline["loss"], completed_epoch)
                writer.add_scalar("val/accuracy_pct", best_accuracy, completed_epoch)

            print(f"Epoch {completed_epoch:02d} | starting val acc {best_accuracy:.2f}%")

        for epoch in range(completed_epoch + 1, epochs + 1):
            train_loss = train_one_epoch(
                model, train_loader, optimizer, device, label_smoothing=label_smoothing
            )
            val = evaluate(model, val_loader, device)

            improved = val["accuracy"] > best_accuracy
            best_accuracy = max(best_accuracy, val["accuracy"])
            metrics = {
                **val,
                "train_loss": train_loss,
                "best_accuracy": best_accuracy,
            }

            if improved:
                save_checkpoint(best_path, model, epoch=epoch, metrics=metrics)
            save_checkpoint(last_path, model, optimizer, epoch=epoch, metrics=metrics)

            if writer is not None:
                writer.add_scalar("train/loss", train_loss, epoch)
                writer.add_scalar("val/loss", val["loss"], epoch)
                writer.add_scalar("val/accuracy_pct", val["accuracy"], epoch)
                writer.flush()

            history.append({"epoch": epoch, **metrics})
            print(
                f"Epoch {epoch:02d} | train loss {train_loss:.4f} | "
                f"val loss {val['loss']:.4f} | val acc {val['accuracy']:.2f}%"
                f"{' | saved best' if improved else ''}"
            )

    return history