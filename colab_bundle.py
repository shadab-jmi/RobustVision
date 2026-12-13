import argparse
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

import torch

from models import cifar_resnet18, small_cnn


def import_bundle(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as bundle, tempfile.TemporaryDirectory(dir=destination) as temp:
        names = bundle.namelist()
        required = {"run.json", "runtime.json", "epochs.csv", "best.pt", "last.pt"}
        allowed = required | {"calibration.json", "evaluation.csv", "smoke-nll.png", "events.jsonl"}
        if not required <= set(names) <= allowed or len(names) != len(set(names)):
            raise ValueError("Unexpected or incomplete run bundle")
        folder = Path(temp) / "run"
        bundle.extractall(folder)
        meta = json.loads((folder / "run.json").read_text())
        config = meta["config"]
        model = small_cnn() if config["model"] == "cnn" else cifar_resnet18()
        tag = "C" if config["model"] == "cnn" else "R"
        policy = "S" if config["policy"] == "standard" else "A"
        seed = int(config["seed"])
        run_id = f"{tag}-{policy}-seed{seed}"
        if meta["run_id"] != run_id:
            raise ValueError("Unexpected run identifier")
        for name in ("best.pt", "last.pt"):
            state = torch.load(folder / name, map_location="cpu", weights_only=True)
            if state["metadata"] != meta:
                raise ValueError(f"Run metadata mismatch in {name}")
            model.load_state_dict(state["model"])
            with torch.no_grad():
                logits = model.eval()(torch.zeros(1, 3, 32, 32))
            if logits.shape != (1, 10) or not torch.isfinite(logits).all():
                raise ValueError(f"Invalid reloaded output from {name}")
            del state
        target = destination / "smoke" / run_id if config.get("smoke") else destination / run_id
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(f"Choose a fresh import destination: {target}")
        folder.rename(target)
        return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--destination", type=Path, default=Path("checkpoints/colab-import"))
    args = parser.parse_args()
    print("Reloaded best and last checkpoints:", import_bundle(args.archive, args.destination))
