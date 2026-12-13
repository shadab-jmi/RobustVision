"""Build the local dashboard subset from verified CIFAR data and Phase 5 predictions."""
import json
from pathlib import Path

import numpy as np
from torchvision.datasets import CIFAR10

from data import CORRUPTIONS, CorruptionSet


def prepare():
    root = Path("data")
    dataset = CIFAR10(root, train=False)
    labels = np.array(dataset.targets)
    manifest = json.loads(Path("demo/manifest.json").read_text())
    indices = np.asarray(manifest["indices"])
    np.testing.assert_array_equal(labels[indices], manifest["labels"])
    assert dataset.classes == manifest["classes"]
    arrays = {"clean": dataset.data[indices]}
    for corruption in CORRUPTIONS:
        arrays[corruption] = np.stack([CorruptionSet(root, corruption, level, labels).images[indices]
                                      for level in range(1, 6)])
    dest = Path("demo")
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest / "samples.npz", **arrays)


if __name__ == "__main__":
    prepare()
