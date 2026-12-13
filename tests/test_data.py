import json

import numpy as np
import pytest
import torch

from data import CORRUPTIONS, CorruptionSet, fixed_split, image_transform


def test_saved_split(tmp_path):
    labels = np.tile(np.arange(10), 5000)
    path = tmp_path / "split.json"
    train, val = fixed_split(labels, path)
    assert len(train) == 45000 and len(val) == 5000
    np.testing.assert_array_equal(np.sort(np.r_[train, val]), np.arange(50000))
    np.testing.assert_array_equal(np.bincount(labels[train]), np.full(10, 4500))
    np.testing.assert_array_equal(np.bincount(labels[val]), np.full(10, 500))
    for first, repeated in zip((train, val), fixed_split(labels, path), strict=True):
        np.testing.assert_array_equal(first, repeated)
    record = json.loads(path.read_text())
    record["validation"][0] = record["train"][0]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Saved split"):
        fixed_split(labels, path)


def test_transform():
    image = np.full((32, 32, 3), 128, dtype=np.uint8)
    result = image_transform()(image)
    assert result.dtype == torch.float32 and result.shape == (3, 32, 32)
    assert torch.equal(result, image_transform()(image))
    augmented = image_transform(augmented=True)(image)
    assert augmented.shape == result.shape and torch.isfinite(augmented).all()


def test_severity_boundaries(tmp_path, monkeypatch):
    pixels = (np.arange(50000) % 251).astype(np.uint8)
    images = np.broadcast_to(pixels[:, None, None, None], (50000, 32, 32, 3))
    labels = np.tile(np.arange(10000) % 10, 5)
    monkeypatch.setattr(np, "load", lambda path, mmap_mode: labels if path.stem == "labels" else images)
    for severity in range(1, 6):
        dataset = CorruptionSet(tmp_path, "fog", severity, labels[:10000])
        assert len(dataset) == 10000
        for index in (0, 9999):
            row = (severity - 1) * 10000 + index
            tensor, label = dataset[index]
            assert torch.equal(tensor, image_transform()(images[row].copy()))
            assert label == labels[row]
    with pytest.raises(ValueError, match="label order"):
        CorruptionSet(tmp_path, "fog", 3, labels[:10000][::-1])


@pytest.mark.parametrize("name,level", [("speckle_noise", 1), ("fog", 0), ("fog", 6), ("fog", True)])
def test_invalid_condition(tmp_path, name, level):
    with pytest.raises(ValueError, match="standard corruption"):
        CorruptionSet(tmp_path, name, level, [])


def test_missing_dataset(tmp_path):
    assert len(set(CORRUPTIONS)) == 15
    with pytest.raises(FileNotFoundError, match="fog.npy"):
        CorruptionSet(tmp_path, "fog", 1, [])
