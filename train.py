import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Subset

from data import training_sets
from models import cifar_resnet18, small_cnn


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def choose_device(request):
    if request == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if request == "auto":
        request = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(request)


def rng_state(generator):
    algorithm, keys, position, has_gauss, cached = np.random.get_state()
    return {
        "python": random.getstate(), "numpy": (algorithm, keys.tolist(), position, has_gauss, cached),
        "torch": torch.get_rng_state(), "loader": generator.get_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state, generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    generator.set_state(state["loader"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def epoch_metrics(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = count = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite cross-entropy")
            if training:
                loss.backward()
                optimizer.step()
            count += len(labels)
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
    return total_loss / count, correct / count


def save_checkpoint(path, state):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        torch.save(state, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_log(folder, history):
    with (folder / "epochs.csv.tmp").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
    (folder / "epochs.csv.tmp").replace(folder / "epochs.csv")


def source_revision():
    archived_revision = Path(__file__).with_name("REVISION")
    if archived_revision.is_file():
        return archived_revision.read_text().strip()
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def train(config, root, folder, device, resume=False):
    seed = config["seed"]
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    generator = torch.Generator().manual_seed(seed)

    train_set, val_set = training_sets(root, augmented=config["policy"] == "augmented")
    if config.get("smoke"):
        train_set = Subset(train_set, range(128))
        val_set = Subset(val_set, range(64))
    options = dict(batch_size=config["batch_size"], num_workers=config["workers"],
                   worker_init_fn=seed_worker, generator=generator)
    training = DataLoader(train_set, shuffle=True, **options)
    validation = DataLoader(val_set, shuffle=False, **options)
    model = (small_cnn() if config["model"] == "cnn" else cifar_resnet18()).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config["lr"], momentum=config["momentum"],
                                weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    metadata = {
        "run_id": folder.name, "config": config, "device": str(device),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine(),
        "parameters": sum(p.numel() for p in model.parameters()),
        "deterministic_algorithms": True, "cudnn_benchmark": False, "mixed_precision": False,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "python": platform.python_version(),
        "versions": {p: version(p) for p in ("torch", "torchvision", "numpy", "PyYAML")},
        "git_revision": source_revision(),
        "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                          for name in ("models.py", "data.py", "train.py")},
        "dataset": {"name": "CIFAR-10", "split_seed": 42, "train_size": len(train_set),
                    "validation_size": len(val_set), "split_sha256": hashlib.sha256(
                        (root / "split-42.json").read_bytes()).hexdigest()},
    }
    last, best = folder / "last.pt", folder / "best.pt"
    history = []
    best_epoch = 0
    best_score = (-math.inf, -math.inf)
    if resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if metadata != state["metadata"]:
            raise ValueError("Run settings, dataset, revision or environment changed since checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        restore_rng(state["rng"], generator)
        history, best_epoch, best_score = state["history"], state["best_epoch"], state["best_score"]
        if best_epoch == state["epoch"]:
            save_checkpoint(best, state)
        elif not best.is_file():
            raise FileNotFoundError(f"Missing best validation checkpoint: {best}")
        write_log(folder, history)
        del state
    else:
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")

    for epoch in range(len(history) + 1, config["epochs"] + 1):
        start = monotonic()
        lr = optimizer.param_groups[0]["lr"]
        loss, acc = epoch_metrics(model, training, device, optimizer)
        nll, val_acc = epoch_metrics(model, validation, device)
        scheduler.step()
        score = (val_acc, -nll)
        if score > best_score:
            best_epoch, best_score = epoch, score
        history.append({
            "run_id": folder.name, "seed": seed, "device": str(device), "epoch": epoch,
            "train_loss": loss, "train_accuracy": acc, "validation_nll": nll,
            "validation_accuracy": val_acc, "lr": lr, "seconds": monotonic() - start,
        })
        state = dict(metadata=metadata, epoch=epoch, model=model.state_dict(),
                     optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     rng=rng_state(generator), history=history, best_epoch=best_epoch,
                     best_score=best_score)
        save_checkpoint(last, state)
        if epoch == best_epoch:
            save_checkpoint(best, state)
        write_log(folder, history)
        print(f"Epoch {epoch}: validation accuracy {val_acc:.4f}, NLL {nll:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints"))
    parser.add_argument("--model", choices=["cnn", "resnet18"])
    parser.add_argument("--policy", choices=["standard", "augmented"])
    for key in ("seed", "epochs", "batch_size", "workers"):
        parser.add_argument("--" + key.replace("_", "-"), type=int, dest=key)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    for key in ("model", "policy", "seed", "epochs", "batch_size", "workers"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if config["model"] not in ("cnn", "resnet18") or config["policy"] not in ("standard", "augmented"):
        parser.error("Unknown model or training policy")
    if min(config["epochs"], config["batch_size"]) < 1 or config["workers"] < 0:
        parser.error("Epochs and batch size must be positive and workers nonnegative")
    model_id = "C" if config["model"] == "cnn" else "R"
    policy_id = "A" if config["policy"] == "augmented" else "S"
    folder = args.output / f"{model_id}-{policy_id}-seed{config['seed']}"
    train(config, args.root, folder, choose_device(args.device), args.resume)


if __name__ == "__main__":
    main()
