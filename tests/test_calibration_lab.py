import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


def test_manual_calibration_is_sample_only():
    rid = "R-A-seed42"
    folder = Path("results/phase5") / rid
    if not (Path("checkpoints/colab-import") / rid / "best.pt").exists():
        pytest.skip("Private checkpoint required for live sample comparison")
    fitted = json.loads((folder/"calibration.json").read_text())["temperature"]
    app = AppTest.from_file(Path("app.py").resolve(), default_timeout=40).run()
    app.sidebar.radio[0].set_value("Calibration Lab").run()
    assert not app.exception and not app.warning
    baseline = app.dataframe[1].value.copy()
    rows = pd.read_csv(folder/"evaluation.csv")
    for row, (_, group) in zip(baseline.to_dict("records"), rows.groupby(["dataset","calibrated"]), strict=True):
        assert row["ECE (fraction)"] == pytest.approx(group.ece.mean())
        assert row["NLL (nats)"] == pytest.approx(group.nll.mean())
        assert row["Mean entropy (nats)"] == pytest.approx(group.mean_entropy.mean())
    app.slider[0].set_value(4.5).run()
    sample = app.dataframe[0].value
    assert sample["Predicted class"].nunique() == 1
    assert sample["Confidence (%)"].iloc[2] < sample["Confidence (%)"].iloc[0]
    assert sample["Entropy (nats)"].iloc[2] > sample["Entropy (nats)"].iloc[0]
    pd.testing.assert_frame_equal(baseline, app.dataframe[1].value)
    app.button[0].click().run()
    assert app.dataframe[0].value.Temperature.iloc[2] == pytest.approx(fitted)
    next(w for w in app.selectbox if w.label == "Image condition").set_value("fog").run()
    next(w for w in app.slider if w.label == "Corruption severity").set_value(5).run()
    assert not app.exception and not app.warning
