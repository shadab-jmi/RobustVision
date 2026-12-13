import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy
from torchvision.datasets import CIFAR10

from calibration import fit_temperature
from data import CORRUPTIONS, CorruptionSet, image_transform, training_sets
from models import cifar_resnet18, small_cnn
from smoke import collect
from train import choose_device


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def raw_outputs(path, model, dataset, labels, indices, checkpoint, device):
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if (saved["checkpoint"].item() != checkpoint or saved["condition"].item() != path.stem
                    or not np.array_equal(saved["indices"], indices)
                    or not np.array_equal(saved["labels"], labels)):
                raise ValueError(f"Cached sample identity or checkpoint mismatch: {path}")
            logits = torch.from_numpy(saved["logits"])
            if logits.dtype != torch.float32 or logits.shape != (len(labels), 10) or not torch.isfinite(logits).all():
                raise ValueError(f"Invalid cached logits: {path}")
        return logits
    logits, observed = collect(model, dataset, device, batch_size=128)
    if logits.dtype != torch.float32 or not np.array_equal(observed.numpy(), labels):
        raise ValueError(f"Unexpected logits dtype or sample order: {path.stem}")
    temp = path.with_suffix(".partial")
    with temp.open("wb") as handle:
        np.savez(handle, logits=logits.numpy(), labels=labels, indices=indices,
                 checkpoint=checkpoint, condition=path.stem)
    temp.replace(path)
    return logits


def metrics(logits, labels):
    log_probs = logits.log_softmax(1)
    probs = log_probs.exp()
    confidence, prediction = probs.max(1)
    correct = prediction.eq(labels)
    bins = (confidence * 15).long().clamp(max=14)
    gap = torch.bincount(bins, weights=confidence - correct.double(), minlength=15)
    return dict(accuracy=correct.double().mean().item(), ece=gap.abs().sum().item() / len(labels),
                nll=cross_entropy(logits, labels).item(), mean_confidence=confidence.mean().item(),
                mean_entropy=-(probs * log_probs).sum(1).mean().item())


def save_table(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def accuracy_summary(rows):
    original = [row for row in rows if not row["calibrated"]]
    clean = next(row["accuracy"] for row in original if row["severity"] == 0)
    shifted = [row for row in original if row["severity"]]
    groups = [("all_evaluated_corruptions", shifted)]
    for field in ("corruption", "severity"):
        for value in sorted({row[field] for row in shifted}):
            groups.append((f"{field}={value}", [row for row in shifted if row[field] == value]))
    summary = [dict(run_id=original[0]["run_id"], group="clean", conditions=1,
                    clean_accuracy=clean, mean_accuracy=clean, drop_pp=0.0)]
    for name, group in groups:
        if group:
            mean = sum(row["accuracy"] for row in group) / len(group)
            summary.append(dict(run_id=original[0]["run_id"], group=name, conditions=len(group),
                                clean_accuracy=clean, mean_accuracy=mean, drop_pp=100 * (clean - mean)))
    return summary


def evaluate(root, checkpoints, output, run_id, device, corruptions):
    checkpoint = checkpoints / run_id / "best.pt"
    digest = file_hash(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    meta, cfg = state["metadata"], state["metadata"]["config"]
    if (meta["run_id"] != run_id or cfg.get("smoke") or state["epoch"] != state["best_epoch"]
            or meta["dataset"]["train_size"] != 45000 or meta["dataset"]["validation_size"] != 5000):
        raise ValueError("Expected a research best-validation checkpoint")
    model = small_cnn() if cfg["model"] == "cnn" else cifar_resnet18()
    model.load_state_dict(state["model"])
    del state
    model.to(device).eval()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    _, validation = training_sets(root)
    if len(validation) != 5000 or file_hash(root / "split-42.json") != meta["dataset"]["split_sha256"]:
        raise ValueError("Training and evaluation splits differ")
    folder = output / run_id
    folder.mkdir(parents=True, exist_ok=True)
    indices = np.asarray(validation.indices, dtype=np.int32)
    labels = np.asarray(validation.dataset.targets, dtype=np.uint8)[indices]
    val = raw_outputs(folder / "validation.npz", model, validation, labels, indices, digest, device)
    temp, before, after = fit_temperature(val, torch.tensor(labels, dtype=torch.long))
    fit = dict(run_id=run_id, checkpoint_sha256=digest, temperature=temp, fit_status="success",
               validation_count=len(val), validation_nll_before=before, validation_nll_after=after,
               split_sha256=meta["dataset"]["split_sha256"], training_revision=meta["git_revision"],
               evaluation_device=str(device), evaluation_python=platform.python_version(),
               evaluation_torch=str(torch.__version__))
    tmp = folder / "calibration.tmp"
    tmp.write_text(json.dumps(fit, indent=2) + "\n")
    tmp.replace(folder / "calibration.json")
    clean = CIFAR10(root, train=False, transform=image_transform())
    labels = np.asarray(clean.targets, dtype=np.uint8)
    if len(clean) != 10000 or not np.array_equal(np.bincount(labels), np.full(10, 1000)):
        raise ValueError("Invalid clean test set")
    targets = torch.tensor(labels, dtype=torch.long)
    indices = np.arange(len(labels), dtype=np.int32)
    rows = []
    conditions = [("clean", 0)] + [(name, level) for name in corruptions for level in range(1, 6)]
    for name, level in conditions:
        dataset = clean if level == 0 else CorruptionSet(root, name, level, labels)
        path = folder / (f"{name}_{level}.npz" if level else "clean.npz")
        raw = raw_outputs(path, model, dataset, labels, indices, digest, device).double()
        scaled = raw / temp
        if not torch.equal(raw.argmax(1), scaled.argmax(1)):
            raise ValueError(f"Temperature scaling changed predictions: {run_id}, {path.stem}")
        for calibrated, logits in [(False, raw), (True, scaled)]:
            rows.append(dict(run_id=run_id, architecture=cfg["model"], training_policy=cfg["policy"],
                             seed=cfg["seed"], checkpoint_sha256=digest, dataset="CIFAR-10-C" if level else "CIFAR-10",
                             corruption=name, severity=level, calibrated=calibrated, temperature=temp if calibrated else 1.0,
                             sample_count=len(targets), **metrics(logits, targets)))
    save_table(folder / "evaluation.csv", rows)
    save_table(folder / "accuracy_summary.csv", accuracy_summary(rows))
    print(f"{run_id}: temperature {temp:.4f}; verified {len(conditions)} complete conditions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints/colab-import"))
    parser.add_argument("--output", type=Path, default=Path("results/phase5"))
    parser.add_argument("--run", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--corruptions", nargs="*", choices=CORRUPTIONS, default=CORRUPTIONS)
    args = parser.parse_args()
    if len(set(args.corruptions)) != len(args.corruptions):
        parser.error("Duplicate corruption types")
    evaluate(args.root, args.checkpoints, args.output, args.run, choose_device(args.device), args.corruptions)
