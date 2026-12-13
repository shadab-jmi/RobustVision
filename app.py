from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent / "results"
CONFIGS = {"C-S": "CNN Standard", "C-A": "CNN Augmented",
           "R-S": "ResNet-18 Standard", "R-A": "ResNet-18 Augmented"}
SECTIONS = ["Overview", "Interactive Robustness Lab", "Model Benchmark",
            "Calibration Lab", "Research & Methodology"]


@st.cache_data(show_spinner=False)
def read_csv(path, modified_ns):
    return pd.read_csv(path)


def table(path):
    return read_csv(path, path.stat().st_mtime_ns)


def benchmark(root):
    runs = table(root / "run_manifest.csv")
    seeds = set(runs.seed)
    expected = {f"{config}-seed{seed}" for config in CONFIGS for seed in seeds}
    if (seeds != {42, 123, 2026} or set(runs.run_id) != expected or runs.run_id.duplicated().any()
            or not runs.status.eq("completed").all()):
        raise ValueError("The completed run matrix is incomplete.")
    records = []
    coverage = None
    for run in runs.itertuples():
        data = table(root / "phase5" / run.run_id / "evaluation.csv")
        raw = data[~data.calibrated]
        shift = raw[raw.severity > 0]
        grid = set(zip(shift.corruption, shift.severity))
        types = set(shift.corruption)
        if (not data.run_id.eq(run.run_id).all() or not data.seed.eq(run.seed).all()
                or not data.sample_count.eq(10000).all() or len(raw) != 76 or len(grid) != 75
                or len(types) != 15 or grid != {(c, i) for c in types for i in range(1, 6)}
                or (coverage is not None and coverage != grid)):
            raise ValueError(f"Incomplete or inconsistent evaluation in {run.run_id}.")
        clean = raw.loc[(raw.severity == 0) & (raw.corruption == "clean"), "accuracy"].item()
        records.append((run.run_id.split("-seed")[0], clean * 100, shift.accuracy.mean() * 100))
        coverage = grid
    scores = pd.DataFrame(records, columns=["config", "Clean", "Corrupted"])
    summary = scores.groupby("config")[["Clean","Corrupted"]].agg(["mean","std"]).loc[list(CONFIGS)]
    return summary, len(records), len(seeds), len(coverage), len(types)


def overview():
    st.title("RobustVision")
    st.subheader("Neural Network Robustness and Uncertainty Benchmark")
    st.write("How do image corruptions affect accuracy and confidence, and how much do training augmentation and temperature scaling help?")
    try:
        scores, runs, seeds, conditions, types = benchmark(ROOT)
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Restore the validated run manifest and Phase 5 evaluation CSVs from the release. {error}")
        return
    means = scores.xs("mean", level=1, axis=1)
    metrics = [
        ("Best clean accuracy", f"{means.Clean.max():.2f}%"),
        ("Best corruption mean", f"{means.Corrupted.max():.2f}%"),
        ("Completed runs", runs), ("Shift conditions", conditions),
        ("Training seeds", seeds), ("Corruption types", types)]
    with st.container(horizontal=True):
        for label, value in metrics:
            st.metric(label, value, width=165)

    st.header("Model comparison")
    fig = go.Figure()
    for key, label, color in [("Clean","Clean CIFAR-10","#225d97"),
                              ("Corrupted","Mean CIFAR-10-C","#168479")]:
        fig.add_bar(name=label, x=list(CONFIGS.values()), y=means[key], marker_color=color,
                    error_y=dict(type="data", array=scores[key]["std"]), customdata=scores[key]["std"],
                    hovertemplate="%{x}<br>%{y:.2f}% ± %{customdata:.2f}%<extra>"+label+"</extra>")
    fig.update_layout(barmode="group", yaxis_title="Accuracy (%)", yaxis_range=[0,100],
                      legend_orientation="h", margin=dict(t=12,b=12))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Bars show means across {seeds} training seeds. Error bars show sample SD. Each corruption mean equally weights all {conditions} conditions.")
    st.header("Research findings")
    delta = means.Corrupted
    drop = means.Clean - delta
    st.markdown(f"- Augmentation raised mean corruption accuracy by **{delta['C-A']-delta['C-S']:.2f} percentage points** for the CNN and **{delta['R-A']-delta['R-S']:.2f} points** for ResNet-18.\n"
                f"- **{CONFIGS[means.Clean.idxmax()]}** led on clean images and **{CONFIGS[delta.idxmax()]}** led on corrupted images. The smallest clean-to-corruption drop was **{drop.min():.2f} points** ({CONFIGS[drop.idxmin()]}).\n"
                "- Validation-fitted temperature scaling lowered average ECE and NLL for all four configurations on clean and corrupted data. Every predicted class was preserved.")
    st.caption("Scope: one ten-class dataset, three seeds, 20 epochs and a combined augmentation policy. The benchmark covers predefined image corruptions. Semantic out-of-distribution detection remains untested.")
    report = ROOT / "research_report.pdf"
    if report.is_file():
        st.download_button("Download research report", report.read_bytes(), report.name, "application/pdf")
    else:
        st.warning("Restore results/research_report.pdf from the release to download the report.")


if __name__ == '__main__':
    st.set_page_config(page_title="RobustVision", layout="wide")
    section = st.sidebar.radio("Research dashboard", SECTIONS)
    if section == "Overview":
        overview()
    elif section == 'Interactive Robustness Lab':
        try:
            from robustness_lab import lab
        except ModuleNotFoundError as error:
            st.title(section)
            st.error(f"Install the project requirements.txt for CPU inference. Missing dependency: {error.name}")
            st.stop()
        lab(CONFIGS)
    elif section == "Model Benchmark":
        from model_benchmark import model_benchmark
        model_benchmark(ROOT, CONFIGS, table)
    elif section == "Calibration Lab":
        from calibration_lab import calibration_lab
        calibration_lab(ROOT, CONFIGS, table)
    else:
        from methodology import methodology
        methodology(ROOT)
