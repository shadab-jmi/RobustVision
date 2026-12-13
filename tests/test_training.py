import csv
from pathlib import Path

import pytest
import torch
import yaml
from torch.utils.data import TensorDataset

import train
from models import cifar_resnet18, small_cnn


@pytest.fixture
def training_fixture(tmp_path, monkeypatch):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(123)
    images = torch.rand(8, 3, 32, 32, generator=generator)
    dataset = TensorDataset(images, torch.arange(8))
    monkeypatch.setattr(train, "training_sets", lambda root, augmented: (dataset, dataset))
    (tmp_path / "split-42.json").write_text("fixture")
    config = yaml.safe_load(Path(train.__file__).with_name("config.yaml").read_text())
    config.update(epochs=2, batch_size=4)
    try:
        yield config
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize(("build", "count"), [(small_cnn, 94762), (cifar_resnet18, 11173962)])
def test_models(build, count, training_fixture):
    model = build()
    assert sum(p.numel() for p in model.parameters()) == count
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    weight = next(model.parameters())
    before = weight.detach().clone()
    logits = model(torch.rand(2, 3, 32, 32))
    assert logits.shape == (2, 10)
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 9]))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert not torch.equal(before, weight)


def test_resume_matches_uninterrupted(tmp_path, monkeypatch, training_fixture):
    config = training_fixture
    full, resumed = [tmp_path / name / "C-S-seed42" for name in ("full", "resumed")]
    cpu = torch.device("cpu")
    train.train(config, tmp_path, full, cpu)
    write_log = train.write_log

    def interrupt_after_checkpoint(folder, history):
        raise InterruptedError("interruption before CSV update")

    monkeypatch.setattr(train, "write_log", interrupt_after_checkpoint)
    with pytest.raises(InterruptedError):
        train.train(config, tmp_path, resumed, cpu)
    monkeypatch.setattr(train, "write_log", write_log)
    with pytest.raises(ValueError, match="changed"):
        train.train(dict(config, seed=123), tmp_path, resumed, cpu, resume=True)
    train.train(config, tmp_path, resumed, cpu, resume=True)
    for name in ("last.pt", "best.pt"):
        expected = torch.load(full / name, weights_only=True)
        actual = torch.load(resumed / name, weights_only=True)
        assert actual["epoch"] == expected["epoch"]
        assert actual["scheduler"] == expected["scheduler"]
        assert actual["metadata"] == expected["metadata"]
        assert actual["best_score"] == expected["best_score"]
        for key, value in actual["model"].items():
            assert torch.equal(value, expected["model"][key])
        assert torch.equal(actual["rng"]["loader"], expected["rng"]["loader"])
    with (resumed / "epochs.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [row["epoch"] for row in rows] == ["1", "2"]
    assert float(rows[1]["lr"]) < float(rows[0]["lr"])


def test_gpu_required(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert train.choose_device("auto").type == "cpu"
    with pytest.raises(RuntimeError, match="CUDA"):
        train.choose_device("cuda")


def test_best_uses_accuracy_then_nll(tmp_path, monkeypatch, training_fixture):
    validation = iter([(1.0, 0.75), (0.9, 0.75), (0.5, 0.50)])
    real_epoch = train.epoch_metrics

    def scripted_validation(model, loader, device, optimizer=None):
        if optimizer is None:
            return next(validation)
        return real_epoch(model, loader, device, optimizer)

    monkeypatch.setattr(train, "epoch_metrics", scripted_validation)
    folder = tmp_path / "selection"
    train.train(dict(training_fixture, epochs=3), tmp_path, folder, torch.device("cpu"))
    assert torch.load(folder / "best.pt", weights_only=True)["epoch"] == 2
    assert torch.load(folder / "last.pt", weights_only=True)["epoch"] == 3
