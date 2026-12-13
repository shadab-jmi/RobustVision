import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
from copy import copy
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms


CORRUPTIONS = (
    "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
    "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
    "elastic_transform", "pixelate", "jpeg_compression",
)
CLEAN_URL = "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz"
CORRUPT_URL = "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar"


def unpack(root, url, checksum, members):
    archive = root / url.rsplit("/", 1)[1]
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        staging = Path(temp)
        if not archive.exists():
            with urlopen(url, timeout=120) as source, (staging / archive.name).open("wb") as dest:
                shutil.copyfileobj(source, dest)
            candidate = staging / archive.name
        else:
            candidate = archive
        with candidate.open("rb") as source:
            if hashlib.file_digest(source, "md5").hexdigest() != checksum:
                raise ValueError(f"Archive checksum mismatch: {candidate}")
        if candidate != archive:
            candidate.replace(archive)
        with tarfile.open(archive) as tar:
            for name in members:
                member = tar.getmember(name)
                if not member.isfile():
                    raise ValueError(f"Expected regular archive member: {name}")
                tar.extract(member, staging, filter="data")
        for name in members:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (staging / name).replace(target)


def add_noise(image):
    sigma = torch.empty(()).uniform_(0.02, 0.08)
    return (image + torch.randn_like(image) * sigma).clamp_(0, 1)


def image_transform(augmented=False):
    steps = [transforms.ToTensor()]
    if augmented:
        steps.extend([
            transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
            transforms.RandomApply([add_noise], p=0.25),
            transforms.RandomApply([transforms.GaussianBlur(3, (0.1, 1.0))], p=0.2),
        ])
    steps.append(transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)))
    return transforms.Compose(steps)


def fixed_split(labels, path):
    labels = np.asarray(labels)
    if labels.shape != (50000,) or not np.array_equal(
        np.bincount(labels, minlength=10), np.full(10, 5000)
    ):
        raise ValueError("Expected 5,000 training labels per CIFAR-10 class")
    rng = np.random.default_rng(42)
    by_class = [rng.permutation(np.flatnonzero(labels == c)) for c in range(10)]
    train = np.sort(np.concatenate([indices[:4500] for indices in by_class]))
    val = np.sort(np.concatenate([indices[4500:] for indices in by_class]))
    record = {"seed": 42, "train": train.tolist(), "validation": val.tolist(),
              "train_counts": np.bincount(labels[train]).tolist(),
              "validation_counts": np.bincount(labels[val]).tolist()}
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError(f"Saved split differs from canonical seed-42 split: {path}")
    else:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
            json.dump(record, handle)
        Path(handle.name).replace(path)
    return train, val


def training_sets(root, augmented=False):
    train = datasets.CIFAR10(root, train=True, transform=image_transform(augmented))
    if train.data.shape != (50000, 32, 32, 3) or train.data.dtype != np.uint8:
        raise ValueError("Unexpected clean training image format")
    train_indices, val_indices = fixed_split(train.targets, Path(root) / "split-42.json")
    validation = copy(train)
    validation.transform = image_transform()
    return Subset(train, train_indices), Subset(validation, val_indices)


class CorruptionSet(Dataset):
    def __init__(self, root, corruption, severity, test_labels):
        if corruption not in CORRUPTIONS or type(severity) is not int or not 1 <= severity <= 5:
            raise ValueError("Expected a standard corruption and integer severity from 1 to 5")
        folder = Path(root) / "CIFAR-10-C"
        block = slice((severity - 1) * 10000, severity * 10000)
        images = np.load(folder / f"{corruption}.npy", mmap_mode="r")
        if images.shape != (50000, 32, 32, 3) or images.dtype != np.uint8:
            raise ValueError(f"Unexpected image shape or dtype: {corruption}")
        labels = np.load(folder / "labels.npy", mmap_mode="r")
        if labels.shape != (50000,) or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("Expected 50,000 integer corruption labels")
        self.labels = labels[block]
        if not np.array_equal(self.labels, test_labels):
            raise ValueError(f"CIFAR-10-C label order differs at severity {severity}")
        self.images = images[block]
        self.transform = image_transform()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.transform(self.images[index].copy()), int(self.labels[index])


def verify(root):
    train, val = training_sets(root)
    test = datasets.CIFAR10(root, train=False, transform=image_transform())
    if test.data.shape != (10000, 32, 32, 3) or test.data.dtype != np.uint8 or not np.array_equal(
        np.bincount(test.targets), np.full(10, 1000)
    ):
        raise ValueError("Unexpected clean test images or class counts")
    print(f"Clean train/validation/test: {len(train)}/{len(val)}/{len(test)}")
    for dataset in (val, test):
        check_sample(dataset)
    for corruption in CORRUPTIONS:
        for severity in range(1, 6):
            check_sample(CorruptionSet(root, corruption, severity, test.targets))
    print("Verified all 75 severity blocks, label order, and deterministic samples.")


def check_sample(dataset):
    image, label = dataset[0]
    repeat, repeat_label = dataset[0]
    if (image.shape != (3, 32, 32) or image.dtype != torch.float32 or
            not torch.equal(image, repeat) or label != repeat_label or not 0 <= label < 10):
        raise ValueError("Invalid or nondeterministic evaluation sample")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--prepare", action="store_true", help="Download, verify and extract archives")
    parser.add_argument("--training-only", action="store_true", help="Prepare only the clean train/validation split")
    args = parser.parse_args()
    if args.prepare or (args.training_only and not (args.root / "cifar-10-batches-py").is_dir()):
        clean_files = [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch", "batches.meta"]
        unpack(args.root, CLEAN_URL, datasets.CIFAR10.tgz_md5,
               [f"cifar-10-batches-py/{name}" for name in clean_files])
    if args.prepare and not args.training_only:
        unpack(args.root, CORRUPT_URL, "56bf5dcef84df0e2308c6dcbcbbd8499",
               [f"CIFAR-10-C/{name}.npy" for name in (*CORRUPTIONS, "labels")])
    if args.training_only:
        train_set, validation = training_sets(args.root)
        print(f"Clean training/validation ready: {len(train_set)}/{len(validation)}")
    else:
        verify(args.root)
