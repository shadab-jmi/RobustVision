import csv
import json

import pytest

import run_matrix as matrix


def test_failed_attempt_and_imported_completion(tmp_path, monkeypatch):
    def unavailable(request):
        raise RuntimeError("GPU unavailable")

    monkeypatch.setattr(matrix, "choose_device", unavailable)
    with pytest.raises(RuntimeError, match="GPU unavailable"):
        matrix.run_one(tmp_path, tmp_path, "R-S", 42)
    with (tmp_path / "run_manifest.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == len({r["run_id"] for r in rows}) == 12
    assert rows[0]["status"] == "failed" and "GPU unavailable" in rows[0]["failure_reason"]
    assert all(r["status"] == "pending" for r in rows[1:])

    def finished(config, root, folder, device, resume):
        assert (config["model"], config["policy"], config["epochs"]) == ("resnet18", "standard", 20)
        folder.mkdir()
        (folder / "run.json").write_text(json.dumps(dict(config=config, dataset=dict(
            train_size=45000, validation_size=5000))))
        (folder / "epochs.csv").write_text("epoch\n" + "\n".join(map(str, range(1, 21))))
        for name in ("best.pt", "last.pt"):
            (folder / name).touch()

    monkeypatch.setattr(matrix, "choose_device", lambda request: request)
    monkeypatch.setattr(matrix.torch.cuda, "get_device_name", lambda device: "fixture GPU")
    monkeypatch.setattr(matrix, "train", finished)
    matrix.run_one(tmp_path, tmp_path, "R-S", 42)
    imported = tmp_path / "imports" / "R-S-seed42"
    imported.mkdir(parents=True)
    journal = (tmp_path / "R-S-seed42/events.jsonl").read_bytes()
    assert b"GPU unavailable" in journal
    (imported / "events.jsonl").write_bytes(journal)
    manifest = tmp_path / "imported.csv"
    matrix.manifest(imported.parent, manifest)
    with manifest.open() as handle:
        row = next(csv.DictReader(handle))
    assert row["status"] == "completed" and row["evaluation_coverage"] == "0"
