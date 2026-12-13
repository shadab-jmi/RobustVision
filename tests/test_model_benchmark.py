from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest
from app import CONFIGS, ROOT
from model_benchmark import load_runs, per_seed


def test_seed_statistics_and_calibrated_rows():
    rows = load_runs(ROOT, CONFIGS, [42,123,2026], True, pd.read_csv)
    assert len(rows) == 912 and rows.calibrated.all()
    values = per_seed(rows)
    expected = pd.read_csv(ROOT/"phase6/accuracy.csv", header=[0,1], index_col=0)
    for code,name in CONFIGS.items():
        for column, source in [("Clean (%)","clean_pct"),("Corrupted (%)","corruption_pct"),("Drop (pp)","drop_pp")]:
            assert values.loc[name,column].mean() == pytest.approx(expected.loc[code,(source,"mean")])
            assert values.loc[name,column].std() == pytest.approx(expected.loc[code,(source,"std")])


def test_benchmark_filters():
    app = AppTest.from_file(Path("app.py").resolve(), default_timeout=40).run()
    app.sidebar.radio[0].set_value("Model Benchmark").run()
    assert not app.exception and not app.error
    def select(label, value):
        next(w for w in app.selectbox if w.label == label).set_value(value).run()
    select("Architecture","CNN")
    select("Training seeds",42)
    select("Corruption","fog")
    select("Severity",3)
    select("Evaluation dataset","Corrupted only")
    assert not app.exception and not app.error
    summary = app.dataframe[0].value
    assert list(summary.columns) == ["Corrupted (%)"]
    for code in ["C-S","C-A"]:
        raw = pd.read_csv(ROOT/"phase5"/f"{code}-seed42"/"evaluation.csv")
        expected = raw.query("corruption == 'fog' and severity == 3 and calibrated == False").accuracy.item()
        assert summary.loc[CONFIGS[code],"Corrupted (%)"] == pytest.approx(100*expected, abs=.00051)
    assert len(app.get("download_button")) == 2
