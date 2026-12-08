from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def save_checkpoint(path, model, optimizer=None, epoch=0, *, metrics=None):
    checkpoint = {
        "epoch": epoch,
        "model_state": model.state_dict(),
    }
    if optimizer is not None:
        checkpoint["optimizer_state"] = optimizer.state_dict()
    if metrics is not None:
        checkpoint["metrics"] = metrics

    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
        temporary_path = Path(file.name)

    try:
        torch.save(checkpoint, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_checkpoint(
    path, model, optimizer=None, device="cpu", *, return_metrics=False
):
    checkpoint = torch.load(path, map_location=device, weights_only=True)

    if optimizer is not None and "optimizer_state" not in checkpoint:
        raise ValueError("This checkpoint has no optimizer state.")

    model.load_state_dict(checkpoint["model_state"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])

    if return_metrics:
        return checkpoint["epoch"], checkpoint.get("metrics", {})
    return checkpoint["epoch"]