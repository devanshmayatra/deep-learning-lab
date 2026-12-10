from contextlib import nullcontext
import math
from pathlib import Path

import torch

from .checkpoint import load_checkpoint, save_checkpoint


def train_one_epoch(
    model, loader, optimizer, device, label_smoothing=0.0, *, batch_loss=None
):
    model.train()
    total_loss = 0.0
    total_examples = 0

    for batch in loader:
        optimizer.zero_grad()

        if batch_loss is None:
            images, labels = batch
            logits = model(images.to(device))
            loss = torch.nn.functional.cross_entropy(
                logits, labels.to(device), label_smoothing=label_smoothing
            )
            batch_size = labels.shape[0]
        else:
            loss, batch_size = batch_loss(model, batch, device)

        loss.backward()
        optimizer.step()
        total_loss += loss.item() * batch_size
        total_examples += batch_size

    return total_loss / total_examples


def evaluate(model, loader, device):
    model.eval()

    total_loss = 0.0
    correct = 0
    total_examples = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = torch.nn.functional.cross_entropy(logits, labels)

            batch_size = labels.shape[0]
            total_loss += loss.item() * batch_size
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total_examples += batch_size

    return {
        "loss": total_loss / total_examples,
        "accuracy": 100 * correct / total_examples,
    }


def warmup_cosine_lr(*, epochs, warmup_epochs, peak_lr, min_lr=0.0):
    if not 0 <= warmup_epochs <= epochs - 2:
        raise ValueError("Allow at least two epochs after warmup.")
    if not (0 <= min_lr <= peak_lr and math.isfinite(peak_lr)):
        raise ValueError("Learning rates must be finite and satisfy 0 <= min_lr <= peak_lr.")

    def lr_at_epoch(epoch):
        if not 1 <= epoch <= epochs:
            raise ValueError(f"Schedule epoch must be between 1 and {epochs}.")
        if epoch <= warmup_epochs:
            return peak_lr * epoch / warmup_epochs
        progress = (epoch - warmup_epochs - 1) / (epochs - warmup_epochs - 1)
        return min_lr + (peak_lr - min_lr) * (1 + math.cos(math.pi * progress)) / 2

    return lr_at_epoch

def fit(
    model, train_loader, val_loader, optimizer, device, *,
    epochs, run_dir, completed_epoch=0, resume=False, label_smoothing=0.0,
    tensorboard=True, lr_schedule=None, batch_loss=None,
    val_evaluator=evaluate, monitor="accuracy",
):
    best_key = f"best_{monitor}"
    run_dir = Path(run_dir)
    last_path = run_dir / "last.pt"
    best_path = run_dir / "best.pt"
    if resume:
        if completed_epoch:
            raise ValueError("Use completed_epoch or resume, not both.")
        completed_epoch, metrics = load_checkpoint(
            last_path, model, optimizer, device, return_metrics=True
        )
        best_score = metrics[best_key]
        if best_path.exists():
            best_checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
            best_score = max(best_score, best_checkpoint["metrics"][monitor])
            del best_checkpoint
        else:
            raise FileNotFoundError(best_path)
    else:
        if last_path.exists() or best_path.exists():
            raise FileExistsError("Use resume=True or choose a new run_dir.")
        best_score = float("-inf")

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
            metrics = val_evaluator(model, val_loader, device)
            best_score = metrics[monitor]
            metrics[best_key] = best_score
            save_checkpoint(best_path, model, epoch=completed_epoch, metrics=metrics)
            save_checkpoint(last_path, model, optimizer, completed_epoch, metrics=metrics)
            if writer is not None:
                for name, value in metrics.items():
                    if name != best_key:
                        tag = "accuracy_pct" if name == "accuracy" else name
                        writer.add_scalar(f"val/{tag}", value, completed_epoch)

        for epoch in range(completed_epoch + 1, epochs + 1):
            if lr_schedule is not None:
                lr = float(lr_schedule(epoch))
                if not math.isfinite(lr) or lr < 0:
                    raise ValueError(f"Invalid learning rate at epoch {epoch}: {lr}")
                for group in optimizer.param_groups:
                    group["lr"] = lr

            train_loss = train_one_epoch(
                model, train_loader, optimizer, device, label_smoothing=label_smoothing,
                batch_loss=batch_loss,
            )
            val = val_evaluator(model, val_loader, device)
            improved = val[monitor] > best_score
            best_score = max(best_score, val[monitor])
            metrics = {**val, "train_loss": train_loss, best_key: best_score}
            if lr_schedule is not None:
                metrics["lr"] = lr
            if improved:
                save_checkpoint(best_path, model, epoch=epoch, metrics=metrics)
            save_checkpoint(last_path, model, optimizer, epoch, metrics=metrics)
            if writer is not None:
                writer.add_scalar("train/loss", train_loss, epoch)
                for name, value in val.items():
                    tag = "accuracy_pct" if name == "accuracy" else name
                    writer.add_scalar(f"val/{tag}", value, epoch)
                for group_idx, group in enumerate(optimizer.param_groups):
                    tag = "train/lr" if group_idx == 0 else f"train/lr_group_{group_idx}"
                    writer.add_scalar(tag, group["lr"], epoch)
                writer.flush()
            history.append({"epoch": epoch, **metrics})
            score_text = (
                f"acc {val[monitor]:.2f}%" if monitor == "accuracy"
                else f"{monitor} {val[monitor]:.4f}"
            )
            print(
                f"Epoch {epoch:02d} | train loss {train_loss:.4f} | "
                f"val loss {val['loss']:.4f} | val {score_text}"
                f"{' | saved best' if improved else ''}"
            )

    return history
