from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


def test_overview_and_navigation():
    app = AppTest.from_file(Path("app.py").resolve(), default_timeout=30).run()
    assert not app.exception
    assert [metric.value for metric in app.metric] == ["91.02%", "82.83%", "12", "75", "3", "15"]
    assert len(app.get("plotly_chart")) == 1
    assert len(app.get("download_button")) == 1
    for section in app.sidebar.radio[0].options[1:]:
        app.sidebar.radio[0].set_value(section).run()
        assert app.title[0].value == section
        assert not app.exception


def test_chart_agrees_with_release_and_missing_manifest(tmp_path):
    from app import benchmark

    scores, *_ = benchmark(Path("results"))
    expected = pd.read_csv("results/phase6/accuracy.csv", header=[0, 1], index_col=0)
    for label, source in [("Clean", "clean_pct"), ("Corrupted", "corruption_pct")]:
        for stat in ["mean", "std"]:
            assert scores[label][stat].values == pytest.approx(expected.loc[scores.index, (source, stat)].values)
    with pytest.raises(FileNotFoundError):
        benchmark(tmp_path)
