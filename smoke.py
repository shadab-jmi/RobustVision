import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

from calibration import fit_temperature
from data import CorruptionSet, image_transform, training_sets
from models import cifar_resnet18, small_cnn
from train import choose_device, train


@torch.no_grad()
def collect(model, dataset, device, batch_size=32):
    logits, labels = [], []
    for images, targets in DataLoader(dataset, batch_size=batch_size):
        output = model(images.to(device)).cpu()
        if output.shape != (len(targets), 10) or not torch.isfinite(output).all():
            raise ValueError("Expected ten finite logits per image")
        logits.append(output)
        labels.append(targets)
    return torch.cat(logits), torch.cat(labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--experiment", choices=["C-S", "C-A", "R-S", "R-A"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    device = choose_device(args.device)
    base = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text())
    base.update(smoke=True, epochs=1, batch_size=32, seed=args.seed)
    folder = args.output / "smoke"
    clean = CIFAR10(args.root, train=False, transform=image_transform())
    shifted = CorruptionSet(args.root, "gaussian_noise", 3, clean.targets)
    _, validation = training_sets(args.root)
    rows = []
    for model_name, model_id in [("cnn", "C"), ("resnet18", "R")]:
        for policy, policy_id in [("standard", "S"), ("augmented", "A")]:
            experiment = f"{model_id}-{policy_id}"
            if args.experiment and args.experiment != experiment:
                continue
            run_dir = folder / f"{experiment}-seed{args.seed}"
            config = dict(base, model=model_name, policy=policy)
            train(config, args.root, run_dir, device, resume=(run_dir / "last.pt").is_file())
            state = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
            model = small_cnn() if model_name == "cnn" else cifar_resnet18()
            model.load_state_dict(state["model"])
            model.to(device).eval()
            val_logits, val_labels = collect(model, Subset(validation, range(64)), device)
            temp, before, after = fit_temperature(val_logits, val_labels)
            fit = dict(run_id=run_dir.name, scope="smoke", temperature=temp,
                       validation_count=64, validation_nll_before=before, validation_nll_after=after)
            (run_dir / "calibration.json").write_text(json.dumps(fit, indent=2) + "\n")
            for condition, dataset in [("clean", clean), ("gaussian_noise_3", shifted)]:
                start = perf_counter()
                logits, labels = collect(model, Subset(dataset, range(64)), device)
                seconds = perf_counter() - start
                scaled = logits.double() / temp
                predictions = logits.argmax(1)
                if not torch.equal(predictions, scaled.argmax(1)):
                    raise ValueError("Scaling changed predictions")
                rows.append(dict(scope="smoke", run_id=run_dir.name, condition=condition,
                                 count=len(labels), accuracy=(predictions == labels).double().mean().item(),
                                 nll_before=torch.nn.functional.cross_entropy(logits, labels).item(),
                                 nll_after=torch.nn.functional.cross_entropy(scaled, labels).item(),
                                 inference_seconds=seconds))
    destination = run_dir if args.experiment else folder
    with (destination / "evaluation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    for condition, marker in [("clean", "o"), ("gaussian_noise_3", "x")]:
        selected = [row for row in rows if row["condition"] == condition]
        ax.plot([r["run_id"] for r in selected], [r["nll_after"] for r in selected],
                marker, label=condition)
    ax.set(title="Smoke check · 64 images per condition", ylabel="NLL after temperature scaling")
    ax.legend()
    fig.tight_layout()
    fig.savefig(destination / "smoke-nll.png", dpi=150)
    plt.close(fig)
    print(f"Verified {len(rows)} smoke evaluation rows in {destination}")


if __name__ == "__main__":
    main()
