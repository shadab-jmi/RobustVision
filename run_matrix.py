"""Run one frozen configuration or summarize the research runs in an output directory."""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

from train import choose_device, train


EXPERIMENTS = {"R-S": ("resnet18", "standard"), "C-S": ("cnn", "standard"),
               "R-A": ("resnet18", "augmented"), "C-A": ("cnn", "augmented")}
SEEDS = (42, 123, 2026)
CONFIG = Path(__file__).with_name("config.yaml")


def manifest(output, path):
    rows = []
    for seed in SEEDS:
        for experiment in EXPERIMENTS:
            run_id = f"{experiment}-seed{seed}"
            row = dict(run_id=run_id, seed=seed, target="P1" if seed == 42 else "P2",
                       config="config.yaml", status="pending", device="", started_utc="",
                       updated_utc="", checkpoint="", training_coverage="", evaluation_coverage="0",
                       failure_reason="")
            events = output / f"{run_id}.jsonl"
            if not events.exists():
                events = output / run_id / "events.jsonl"
            if events.exists():
                for line in events.read_text().splitlines():
                    row.update(json.loads(line))
            summary = path.parent / "phase5" / run_id / "accuracy_summary.csv"
            if summary.is_file():
                with summary.open(newline="") as handle:
                    counts = {r["group"]: int(r["conditions"]) for r in csv.DictReader(handle)
                              if r["run_id"] == run_id}
                if counts.get("clean") == 1:
                    row["evaluation_coverage"] = f"clean + {counts.get('all_evaluated_corruptions', 0)}/75"
            rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run_one(output, root, experiment, seed):
    run_id = f"{experiment}-seed{seed}"
    folder = output / run_id
    output.mkdir(parents=True, exist_ok=True)
    journal = output / f"{run_id}.jsonl"
    imported = folder / "events.jsonl"
    if not journal.exists() and imported.exists():
        journal.write_bytes(imported.read_bytes())
    def record(**fields):
        fields["updated_utc"] = datetime.now(timezone.utc).isoformat()
        with journal.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(fields) + "\n")
        manifest(output, output / "run_manifest.csv")

    config = yaml.safe_load(CONFIG.read_text())
    model, policy = EXPERIMENTS[experiment]
    config.update(model=model, policy=policy, seed=seed)
    record(status="running", started_utc=datetime.now(timezone.utc).isoformat(),
           device="cuda requested", failure_reason="")
    try:
        device = choose_device("cuda")
        record(device=torch.cuda.get_device_name(device))
        train(config, root, folder, device, resume=(folder / "last.pt").is_file())
        with (folder / "epochs.csv").open(newline="") as handle:
            epochs = [int(row["epoch"]) for row in csv.DictReader(handle)]
        metadata = json.loads((folder / "run.json").read_text())
        if (epochs != list(range(1, config["epochs"] + 1)) or metadata["config"] != config
                or metadata["dataset"]["train_size"] != 45000
                or metadata["dataset"]["validation_size"] != 5000
                or not all((folder / name).is_file() for name in ("best.pt", "last.pt"))):
            raise ValueError("Incomplete research training artifacts")
    except (Exception, KeyboardInterrupt) as error:
        record(status="failed", failure_reason=f"{type(error).__name__}: {error}")
        raise
    record(status="completed", training_coverage=f"{len(epochs)} epochs; 45000 train; 5000 validation",
           checkpoint=f"{run_id}/best.pt")
    imported.write_bytes(journal.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=EXPERIMENTS)
    parser.add_argument("--seed", type=int, choices=SEEDS, default=42)
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/colab-import"))
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if args.experiment:
        run_one(args.output, args.root, args.experiment, args.seed)
    manifest(args.output, args.manifest or args.output / "run_manifest.csv")
