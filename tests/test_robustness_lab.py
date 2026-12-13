import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("streamlit")
from robustness_lab import BASE, probabilities, uploaded_image
from data import CORRUPTIONS, CorruptionSet
from run_matrix import EXPERIMENTS, SEEDS
from torchvision.datasets import CIFAR10


def test_demo_alignment():
    manifest = json.loads((BASE / "demo/manifest.json").read_text())
    indices = manifest["indices"]
    assert len(indices) == len(set(indices)) and set(manifest["labels"]) == set(range(10))
    if not (BASE/"demo/samples.npz").exists():
        pytest.skip("Run prepare_demo.py for the official sample comparison")
    with np.load(BASE / "demo/samples.npz") as demo:
        assert set(demo.files) == {"clean", *CORRUPTIONS}
        if not (BASE / "data/CIFAR-10-C/labels.npy").exists():
            pytest.skip("Full local dataset needed for source comparison")
        clean = CIFAR10(BASE / "data", train=False)
        np.testing.assert_array_equal(np.array(clean.targets)[indices], manifest["labels"])
        np.testing.assert_array_equal(clean.data[indices], demo["clean"])
        for name in CORRUPTIONS:
            samples = demo[name]
            for level in range(1,6):
                source = CorruptionSet(BASE / "data", name, level, clean.targets)
                np.testing.assert_array_equal(source.images[indices], samples[level-1])


@pytest.mark.parametrize("code", EXPERIMENTS)
@pytest.mark.parametrize("seed", SEEDS)
def test_live_matches_saved_predictions(code, seed):
    rid = f"{code}-seed{seed}"
    folder = BASE / "results/phase5" / rid
    if not (folder / "clean.npz").exists() or not (BASE/"checkpoints/colab-import"/rid/"best.pt").exists():
        pytest.skip("Private benchmark artifacts required for numerical comparison")
    manifest = json.loads((BASE / "demo/manifest.json").read_text())
    ids = manifest["indices"]
    fit = json.loads((folder/"calibration.json").read_text())
    if not (BASE/"demo/samples.npz").exists():
        pytest.skip("Run prepare_demo.py for the official sample comparison")
    with np.load(BASE / "demo/samples.npz") as demo:
        images = list(demo["clean"]) + list(demo["gaussian_noise"][2])
    arrays = []
    for condition in ["clean","gaussian_noise_3"]:
        with np.load(folder/(condition+".npz")) as data:
            arrays.append(data["logits"][ids].astype(float))
    for scaled in [False, True]:
        actual = probabilities(code, seed, images, scaled)
        logits = np.concatenate(arrays) / (fit["temperature"] if scaled else 1)
        exp = np.exp(logits - logits.max(1,keepdims=True))
        np.testing.assert_allclose(actual, exp / exp.sum(1,keepdims=True), atol=2e-5)
        np.testing.assert_array_equal(actual.argmax(1), logits.argmax(1))
        np.testing.assert_allclose(actual.sum(1), 1)


def test_upload_conversion_and_limit():
    file = io.BytesIO()
    Image.new("L", (47,63)).save(file, "PNG")
    file.size = file.tell()
    assert uploaded_image(file).shape == (32,32,3)
    file.size = 6 * 1024**2
    with pytest.raises(ValueError, match="MiB"):
        uploaded_image(file)


def test_failure_explorer_and_comparison():
    from streamlit.testing.v1 import AppTest
    if not (BASE/"checkpoints/colab-import/R-S-seed42/best.pt").exists():
        pytest.skip("Private seed-42 checkpoints required")
    app = AppTest.from_file(BASE/"app.py", default_timeout=45).run()
    app.sidebar.radio[0].set_value("Interactive Robustness Lab").run()
    app.radio[0].set_value("Selected failure cases").run()
    assert any("Prediction changed" in item.value for item in app.markdown)
    app.checkbox[0].check().run()
    assert len(app.dataframe[0].value) == 4
    app.radio[1].set_value("Calibrated").run()
    assert not app.exception and not app.error


def test_upload_workflow():
    from streamlit.testing.v1 import AppTest
    if not (BASE/"checkpoints/colab-import/R-A-seed42/best.pt").is_file():
        pytest.skip("Private checkpoint required")
    app = AppTest.from_file(BASE/"app.py", default_timeout=45).run()
    app.sidebar.radio[0].set_value("Interactive Robustness Lab").run()
    app.radio[0].set_value("Custom upload").run()
    app.file_uploader[0].upload("bad.png", b"invalid PNG", "image/png").run()
    assert app.error and not app.metric and not app.exception
    app.file_uploader[0].clear().run()
    image = io.BytesIO()
    Image.new("RGB", (40, 40)).save(image, "JPEG")
    app.file_uploader[0].upload("sample.jpg", image.getvalue(), "image/jpeg").run()
    assert len(app.metric) == 1 and not app.error and not app.exception
    assert len(app.get("plotly_chart")) == 1
    assert not any("Correct" in item.value or "Incorrect" in item.value for item in app.caption)


def test_missing_checkpoint_and_invalid_temperature(monkeypatch, tmp_path):
    import robustness_lab as lab
    monkeypatch.setattr(lab, "BASE", tmp_path)
    folder = tmp_path/"results/phase5/R-A-seed42"
    folder.mkdir(parents=True)
    fit = {"run_id":"R-A-seed42", "fit_status":"success", "temperature":1.2, "checkpoint_sha256":"unused"}
    record = folder/"calibration.json"
    record.write_text(json.dumps(fit))
    with pytest.raises(FileNotFoundError, match="best.pt"):
        lab.probabilities("R-A", 42, [], True)
    for temperature in (0, -1, float("nan")):
        record.write_text(json.dumps(dict(fit, temperature=temperature)))
        with pytest.raises(ValueError, match="Invalid calibration"):
            lab.probabilities("R-A", 42, [], True)


def test_missing_private_artifacts_leave_benchmark_available(tmp_path, monkeypatch):
    import shutil
    import robustness_lab as lab
    from streamlit.testing.v1 import AppTest

    shutil.copytree(BASE/"demo", tmp_path/"demo")
    if not (tmp_path/"demo/samples.npz").exists():
        fixture = np.zeros((34,32,32,3), dtype=np.uint8)
        np.savez(tmp_path/"demo/samples.npz", clean=fixture, gaussian_noise=np.stack([fixture]*5))
    folder = tmp_path/"results/phase5/R-A-seed42"
    folder.mkdir(parents=True)
    shutil.copy(BASE/"results/phase5/R-A-seed42/calibration.json", folder)
    monkeypatch.setattr(lab, "BASE", tmp_path)
    app = AppTest.from_file(BASE/"app.py", default_timeout=45).run()
    app.sidebar.radio[0].set_value("Interactive Robustness Lab").run()
    assert "best.pt" in app.error[0].value and not app.metric
    app.sidebar.radio[0].set_value("Calibration Lab").run()
    assert "best.pt" in app.warning[0].value
    assert len(app.dataframe[0].value) == 4
    app.sidebar.radio[0].set_value("Overview").run()
    assert app.metric[0].value == "91.02%" and not app.exception
