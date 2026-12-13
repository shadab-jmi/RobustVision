import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch
from PIL import Image

from artifacts import fetch_weight
from remote_samples import clean_subset, corrupted_sample
from data import CORRUPTIONS, image_transform
from models import cifar_resnet18, small_cnn
from run_matrix import EXPERIMENTS, SEEDS

BASE = Path(__file__).resolve().parent


@st.cache_resource(max_entries=1, show_spinner=False)
def load_model(path, modified_ns, digest, config, seed):
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
            raise ValueError(f"Checkpoint checksum mismatch for {path.parent.name}")
        handle.seek(0)
        state = torch.load(handle, map_location="cpu", weights_only=True)
    arch, policy = EXPERIMENTS[config]
    if path.name == "best.pt":
        meta = state["metadata"]
        cfg = meta["config"]
        if (meta["run_id"] != f"{config}-seed{seed}" or (cfg["model"], cfg["policy"], cfg["seed"]) != (arch, policy, seed)
                or cfg.get("smoke") or state["epoch"] != state["best_epoch"]):
            raise ValueError("Checkpoint configuration differs from the selected run.")
        state = state["model"]
    model = small_cnn() if arch == "cnn" else cifar_resnet18()
    model.load_state_dict(state)
    return model.eval()


def sample_logits(config, seed, images):
    rid = f"{config}-seed{seed}"
    fit = json.loads((BASE / "results/phase5" / rid / "calibration.json").read_text())
    if (fit["run_id"] != rid or fit["fit_status"] != "success" or
            not np.isfinite(fit["temperature"]) or fit["temperature"] <= 0):
        raise ValueError(f"Invalid calibration record for {rid}")
    path = BASE / "checkpoints/colab-import" / rid / "best.pt"
    digest = fit["checkpoint_sha256"]
    release = BASE / "checkpoints/weights" / f"{rid}.pt"
    if release.is_file() or (not path.is_file() and (BASE / "weights.csv").is_file()):
        with (BASE / "weights.csv").open() as handle:
            row = next((r for r in csv.DictReader(handle) if r["run_id"] == rid), None)
        if not row or row["source_sha256"] != digest or row["filename"] != release.name:
            raise ValueError(f"Invalid release manifest for {rid}")
        if not release.is_file():
            fetch_weight(release, row, "https://github.com/shadab-jmi/RobustVision/releases/download/models-v1")
        path, digest = release, row["sha256"]
    model = load_model(path, path.stat().st_mtime_ns, digest, config, seed)
    transform = image_transform()
    with torch.inference_mode():
        logits = model(torch.stack([transform(im) for im in images])).double()
        if logits.shape != (len(images), 10) or not torch.isfinite(logits).all():
            raise ValueError(f"Invalid model output for {rid}")
        return logits, fit["temperature"]


def distribution(logits, temperature):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    return (logits / temperature).softmax(1).numpy()


def probabilities(config, seed, images, scaled):
    logits, temperature = sample_logits(config, seed, images)
    return distribution(logits, temperature if scaled else 1)


def sample_images(position, corruption, level):
    if not (BASE / "demo/samples.npz").is_file():
        images = [clean_subset()[position]]
        if level:
            images.append(corrupted_sample(position, corruption, level))
        return images
    with np.load(BASE / "demo/samples.npz", allow_pickle=False) as samples:
        images = [samples["clean"][position]]
        if level:
            images.append(samples[corruption][level - 1, position])
    return images


def uploaded_image(file):
    if file.size > 5 * 1024 ** 2:
        raise ValueError("Choose an image smaller than 5 MiB.")
    with Image.open(file) as im:
        if im.format not in ("PNG", "JPEG") or im.width * im.height > 12000000:
            raise ValueError("Choose a PNG or JPEG of at most 12 megapixels.")
        return np.array(im.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR))


def describe(p, classes):
    label = p.argmax()
    nonzero = p[p > 0]
    return classes[label], float(p[label]), float(-(nonzero * np.log(nonzero)).sum())


def lab(configs):
    st.title("Interactive Robustness Lab")
    source = st.radio("Image source", ["Benchmark samples", "Selected failure cases", "Custom upload"], horizontal=True)
    failure = source == "Selected failure cases"
    config = st.selectbox("Model and training policy", list(configs), index=3, format_func=configs.get,
                          key="lab-model") if not failure else "R-S"
    seed = st.selectbox("Training seed", SEEDS) if not failure else 42
    scaled = st.radio("Probability display", ["Original", "Calibrated"], horizontal=True) == "Calibrated"
    try:
        manifest = json.loads((BASE / "demo/manifest.json").read_text())
        classes = manifest["classes"]
        truth = None
        if source == "Custom upload":
            st.warning("These models recognize ten CIFAR-10 classes. Unrelated images can receive confident but meaningless predictions.")
            file = st.file_uploader("Upload a PNG or JPEG (up to 5 MiB)", type=["png","jpg","jpeg"])
            if file is None:
                return
            try:
                image = uploaded_image(file)
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                st.error(f"Cannot read this upload. Choose a valid PNG or JPEG. {error}")
                return
            images, titles = [image], ["Custom image"]
        else:
            if failure:
                st.caption("Standard ResNet-18, seed 42 · Gaussian noise 3. These four clean-correct cases had the highest original confidence among shifted errors. Selection does not measure prevalence.")
                choices = manifest["failure_indices"]
                corruption, level = "gaussian_noise", 3
            else:
                category = st.selectbox("Ground-truth class", classes)
                choices = [i for i,y in zip(manifest["indices"], manifest["labels"]) if classes[y] == category]
                corruption = st.selectbox("Condition", ["clean", *CORRUPTIONS], index=1)
                level = st.slider("Severity", 1, 5, 3) if corruption != "clean" else 0
            key = "failure-index" if failure else "sample-" + category
            if st.button("Random sample"):
                st.session_state[key] = random.choice(choices)
            idx = st.selectbox("Original test index", choices, key=key)
            pos = manifest["indices"].index(idx)
            truth = classes[manifest["labels"][pos]]
            images = sample_images(pos, corruption, level)
            titles = ["Clean"]
            if level:
                titles.append(f"{corruption.replace('_',' ').title()} · severity {level}")
            st.caption(f"CIFAR-10 test image {idx} · Ground truth: {truth} · Verified demonstration subset")
        with st.spinner("Running CPU inference…"):
            probs = probabilities(config, seed, images, scaled)
        fig = go.Figure()
        for col, title, im, p in zip(st.columns(len(images)), titles, images, probs):
            pred, confidence, entropy = describe(p, classes)
            col.subheader(title)
            col.image(Image.fromarray(im).resize((192,192), Image.Resampling.NEAREST), caption="32 × 32 model input")
            col.metric(pred.title(), f"{confidence:.2%}")
            col.caption(f"Entropy {entropy:.3f} nats" + (f" · {'Correct' if pred == truth else 'Incorrect'}" if truth else ""))
            fig.add_bar(name=title, y=classes, x=p.tolist(), orientation="h")
        if len(images) == 2:
            change = "changed" if probs[0].argmax() != probs[1].argmax() else "stayed the same"
            st.write(f"Prediction {change}. Top-class confidence change: {100*(probs[1].max()-probs[0].max()):+.2f} percentage points.")
        fig.update_layout(barmode="group", xaxis=dict(title="Class probability", tickformat=".0%", range=[0,1]))
        st.plotly_chart(fig, width="stretch")
        if truth and st.checkbox("Compare all four configurations"):
            rows = []
            with st.spinner("Comparing models on CPU…"):
                for code, name in configs.items():
                    values = probs if code == config else probabilities(code, seed, images, scaled)
                    row = {"Configuration": name}
                    for title,p in zip(titles, values):
                        pred, conf, entropy = describe(p, classes)
                        row.update({f"{title} prediction": pred, f"{title} confidence": f"{conf:.2%}",
                                    f"{title} entropy (nats)": round(entropy,3), f"{title} correct": pred == truth})
                    if len(images) == 2:
                        row["Prediction changed"] = values[0].argmax() != values[1].argmax()
                    rows.append(row)
            st.dataframe(rows, hide_index=True)
    except (OSError, KeyError, ValueError, Image.DecompressionBombError) as error:
        st.error(f"{error}. For missing research files, restore the matching run and calibration record using the README. Run python data.py --prepare and python prepare_demo.py locally for benchmark images.")
