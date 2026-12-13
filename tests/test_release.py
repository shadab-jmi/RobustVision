import csv
import json
import sys

import pytest
import torch

import analyze
import smoke


def test_incomplete_analysis_grid(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "results/phase5/R-S-seed42"
    folder.mkdir(parents=True)
    (folder / "evaluation.csv").write_text("calibrated,corruption,severity\nFalse,clean,0\n")
    with pytest.raises(ValueError, match="Incomplete condition grid"):
        analyze.analyze()


def test_smoke_pipeline(tmp_path, monkeypatch):
    from torch.utils.data import TensorDataset
    import train

    images = torch.rand(128, 3, 32, 32)
    labels = torch.arange(128) % 10
    dataset = TensorDataset(images, labels)
    dataset.targets = labels.tolist()
    monkeypatch.setattr(train, "training_sets", lambda *args, **kwargs: (dataset, dataset))
    monkeypatch.setattr(smoke, "training_sets", lambda *args, **kwargs: (dataset, dataset))
    monkeypatch.setattr(smoke, "CIFAR10", lambda *args, **kwargs: dataset)
    monkeypatch.setattr(smoke, "CorruptionSet", lambda *args: dataset)
    (tmp_path / "split-42.json").write_text("synthetic fixture")
    monkeypatch.setattr(sys, "argv", ["smoke.py", "--root", str(tmp_path), "--output", str(tmp_path),
                                      "--experiment", "C-S"])
    smoke.main()
    folder = tmp_path / "smoke/C-S-seed42"
    state = torch.load(folder / "best.pt", weights_only=True)
    fit = json.loads((folder / "calibration.json").read_text())
    assert state["metadata"]["run_id"] == fit["run_id"] == folder.name
    rows = list(csv.DictReader((folder / "evaluation.csv").read_text().splitlines()))
    assert {r["condition"] for r in rows} == {"clean", "gaussian_noise_3"}
    assert all(r["run_id"] == folder.name and int(r["count"]) == 64 for r in rows)
    assert (folder / "smoke-nll.png").read_bytes().startswith(b"\x89PNG")
