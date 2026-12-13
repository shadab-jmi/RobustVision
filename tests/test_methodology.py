from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest


def test_methodology_artifacts():
    app = AppTest.from_file(Path("app.py").resolve(), default_timeout=30).run()
    app.sidebar.radio[0].set_value("Research & Methodology").run()
    assert not app.exception and not app.warning
    assert app.title[0].value == "Research & Methodology"
    assert len(app.table[0].value) == 6
    choices = app.selectbox[0].options
    expected = {"README.md", "config.yaml", "results/run_manifest.csv", "results/artifact_manifest.csv"}
    expected.update(p.as_posix() for p in Path("results/phase6").iterdir() if p.suffix in {".csv",".png"})
    assert set(choices) == expected
    assert [b.label for b in app.get("download_button")] == ["Download research report (PDF)", "Download selected file"]
