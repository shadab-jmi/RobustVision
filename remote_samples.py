"""Load the selected official CIFAR images from their data hosts on demand."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image
import pyarrow.parquet as parquet
import streamlit as st

DEMO = Path(__file__).resolve().parent / "demo"
TEST_SPLIT = "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/test-00000-of-00001.parquet"
ARCHIVE = "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar"


def verify(pixels, expected):
    if hashlib.sha256(pixels).hexdigest() != expected:
        raise ValueError("The downloaded image differs from the verified benchmark sample.")


@st.cache_data(show_spinner=False)
def clean_subset():
    indices = json.loads((DEMO / "manifest.json").read_text())["indices"]
    hashes = json.loads((DEMO / "source-index.json").read_text())["sha256"]["clean"]
    with urlopen(TEST_SPLIT, timeout=60) as response:
        table = parquet.read_table(BytesIO(response.read()), columns=["img"])
    images = []
    for index, digest in zip(indices, hashes, strict=True):
        with Image.open(BytesIO(table["img"][index].as_py()["bytes"])) as image:
            pixels = np.array(image.convert("RGB"))
        verify(pixels.tobytes(), digest)
        images.append(pixels)
    return images


@st.cache_data(max_entries=128, show_spinner=False)
def corrupted_sample(position, corruption, level):
    indices = json.loads((DEMO / "manifest.json").read_text())["indices"]
    source = json.loads((DEMO / "source-index.json").read_text())
    size = 32 * 32 * 3
    row = (level - 1) * 10000 + indices[position]
    start = source["offsets"][corruption] + row * size
    end = start + size - 1
    request = Request(f"{ARCHIVE}?download=1&offset={start}", headers={"Range": f"bytes={start}-{end}"})
    with urlopen(request, timeout=45) as response:
        if response.status != 206:
            raise OSError("The CIFAR-10-C host did not return the requested image range.")
        pixels = response.read(size + 1)
    verify(pixels, source["sha256"][corruption][(level - 1) * len(indices) + position])
    return np.frombuffer(pixels, dtype=np.uint8).reshape(32, 32, 3)
