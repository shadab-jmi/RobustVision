import pandas as pd
import plotly.express as px
import streamlit as st


COLORS = {"CNN Standard": "#335b9b", "CNN Augmented": "#127c83",
          "ResNet-18 Standard": "#88549f", "ResNet-18 Augmented": "#ac6229"}


def load_runs(root, names, seeds, scaled, table):
    frames = []
    grid = None
    for code, name in names.items():
        for seed in seeds:
            rid = f"{code}-seed{seed}"
            data = table(root / "phase5" / rid / "evaluation.csv")
            rows = data.loc[data.calibrated.eq(scaled)].copy()
            pairs = set(zip(rows.corruption, rows.severity))
            shifted = set(rows.loc[rows.severity.gt(0), "corruption"])
            expected = {("clean", 0)} | {(c, i) for c in shifted for i in range(1, 6)}
            if (len(rows) != 76 or len(shifted) != 15 or pairs != expected or
                    (grid is not None and pairs != grid) or not rows.run_id.eq(rid).all()
                    or not rows.seed.eq(seed).all() or not rows.sample_count.eq(10000).all()
                    or not rows.accuracy.between(0, 1).all()):
                raise ValueError(f"Incomplete or inconsistent benchmark rows for {rid}")
            grid = pairs
            rows["Configuration"] = name
            frames.append(rows)
    return pd.concat(frames, ignore_index=True)


def per_seed(rows):
    grouped = rows.groupby(["Configuration", "seed", rows.severity.gt(0)])["accuracy"].mean().unstack()
    grouped = grouped.rename(columns={False: "Clean (%)", True: "Corrupted (%)"}) * 100
    if len(grouped.columns) == 2:
        grouped["Drop (pp)"] = grouped["Clean (%)"] - grouped["Corrupted (%)"]
    return grouped


def training(root, names, seeds, table):
    histories = []
    for code, name in names.items():
        for seed in seeds:
            rid = f"{code}-seed{seed}"
            path = root.parent / "checkpoints/colab-import" / rid / "epochs.csv"
            if not path.is_file():
                path = root / "training" / rid / "epochs.csv"
            if not path.is_file():
                st.warning(f"Restore epochs.csv from the {rid} training archive to display the selected training curves.")
                return
            log = table(path)
            if list(log.epoch) != list(range(1, 21)) or not log.run_id.eq(rid).all() or not log.seed.eq(seed).all():
                st.warning(f"Incomplete epoch history for {rid}. Restore the verified training archive.")
                return
            histories.append(log.assign(Configuration=name))
    metrics = {"Training loss (nats)": "train_loss", "Validation loss (nats)": "validation_nll",
               "Training accuracy (%)": "train_accuracy", "Validation accuracy (%)": "validation_accuracy"}
    label = st.selectbox("Epoch metric", list(metrics))
    field = metrics[label]
    curve = pd.concat(histories).groupby(["Configuration", "epoch"], as_index=False)[field].mean()
    if field.endswith("accuracy"):
        curve[field] *= 100
    st.plotly_chart(px.line(curve, x="epoch", y=field, color="Configuration", color_discrete_map=COLORS,
                            labels={field: label, "epoch": "Epoch"}))


def model_benchmark(root, configs, table):
    st.title("Model Benchmark")
    a, b, c = st.columns(3)
    architecture = a.selectbox("Architecture", ["Both", "CNN", "ResNet-18"])
    policy = b.selectbox("Training policy", ["Both", "Standard", "Augmented"])
    selection = c.selectbox("Training seeds", ["All three", 42, 123, 2026])
    seeds = [42, 123, 2026] if selection == "All three" else [selection]
    options = [code for code,name in configs.items() if (architecture == "Both" or name.startswith(architecture))
               and (policy == "Both" or name.endswith(policy))]
    codes = st.multiselect("Configurations", options, default=options, format_func=configs.get)
    names = {code: configs[code] for code in codes}
    if not names:
        st.info("Select at least one configuration.")
        return
    state = st.radio("Evaluation probabilities", ["Original", "Calibrated"], horizontal=True)
    try:
        data = load_runs(root, names, seeds, state == "Calibrated", table)
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Restore the selected Phase 5 evaluation CSVs. {error}")
        return
    scope = st.selectbox("Evaluation dataset", ["Clean and corrupted", "Clean only", "Corrupted only"])
    filtered = data
    if scope != "Clean only":
        a,b = st.columns(2)
        corruption = a.selectbox("Corruption", ["All", *sorted(set(data.corruption) - {"clean"})])
        severity = b.selectbox("Severity", ["All", 1, 2, 3, 4, 5])
        if corruption != "All":
            filtered = filtered[filtered.corruption.isin(["clean", corruption])]
        if severity != "All":
            filtered = filtered[filtered.severity.isin([0, severity])]
        if scope == "Corrupted only":
            filtered = filtered[filtered.severity.gt(0)]
    else:
        filtered = filtered[filtered.severity.eq(0)]

    results = per_seed(filtered)
    means = results.groupby(level=0).mean()
    st.header("Accuracy comparison")
    st.caption("Condition means are computed within each seed before averaging seeds. Drop is clean minus mean corrupted accuracy in percentage points.")
    bars = means.filter(like="(%)").reset_index().melt("Configuration", var_name="Dataset", value_name="Accuracy (%)")
    st.plotly_chart(px.bar(bars, x="Dataset", y="Accuracy (%)", color="Configuration", barmode="group",
                           color_discrete_map=COLORS, range_y=[0,100]))
    st.dataframe(means.round(3))
    st.subheader("Augmentation impact")
    paired = {}
    for arch in ["CNN","ResNet-18"]:
        standard, augmented = f"{arch} Standard", f"{arch} Augmented"
        if {standard, augmented} <= set(names.values()):
            paired[arch] = (results.loc[augmented] - results.loc[standard]).mean()
    if paired:
        st.caption("Augmented minus standard, paired by seed on the selected conditions. Positive accuracy differences indicate improvement.")
        st.dataframe(pd.DataFrame(paired).T.rename(columns={"Clean (%)":"Clean gain (pp)",
                     "Corrupted (%)":"Corrupted gain (pp)", "Drop (pp)":"Change in drop (pp)"}))
    else:
        st.info("Select both training policies for an architecture to see its paired comparison.")

    st.subheader("Seed consistency")
    st.dataframe(results)
    if len(seeds) > 1:
        st.dataframe(results.groupby(level=0).agg(["mean", "std"]))
        st.caption("SD is the sample standard deviation across three training seeds.")

    if scope != "Clean only":
        st.header("Accuracy by severity")
        st.caption("The curve includes clean at zero and all five severities for the selected corruption or corruption mean.")
        curve = data if corruption == "All" else data[data.corruption.isin(["clean",corruption])]
        curve = curve.groupby(["Configuration","seed","severity"]).accuracy.mean().groupby(
            ["Configuration","severity"]).mean().mul(100).rename("Accuracy (%)").reset_index()
        st.plotly_chart(px.line(curve, x="severity", y="Accuracy (%)", color="Configuration",
                                color_discrete_map=COLORS, markers=True, labels={"severity":"Severity (0 = clean)"}))
        st.subheader("Full corruption grid")
        name = st.selectbox("Heatmap configuration", list(names.values()))
        matrix = data[(data.Configuration == name) & data.severity.gt(0)].pivot_table(
            index="corruption",columns="severity",values="accuracy") * 100
        fig = px.imshow(matrix, zmin=0,zmax=100, aspect="auto", color_continuous_scale="Viridis",
                        labels={"x":"Severity","y":"Corruption","color":"Accuracy (%)"})
        fig.update_traces(hovertemplate="%{y} · severity %{x}<br>Accuracy %{z:.4f}%<extra></extra>")
        st.plotly_chart(fig)

    st.header("Training history")
    st.caption("Each epoch shows the mean across the selected seeds.")
    training(root, names, seeds, table)
    with st.expander("Fixed confusion matrices · standard ResNet-18, seed 42"):
        diagnostic = root / "phase6/diagnostics.png"
        if diagnostic.is_file():
            st.image(str(diagnostic), caption="Clean and Gaussian noise severity 3 · 10,000 images each. Confusion matrices are in the right column.")
        else:
            st.warning("Restore results/phase6/diagnostics.png from the release.")
    with st.expander("Selected evaluation metrics"):
        metric_rows = filtered.groupby(["Configuration","dataset","seed"])[["ece","nll","mean_entropy","mean_confidence"]].mean()
        st.caption(f"{state} probabilities · condition means within seed, then means across selected seeds. ECE and confidence are fractions; NLL and entropy are in nats.")
        st.dataframe(metric_rows.groupby(["Configuration","dataset"]).mean())
    st.header("Benchmark exports")
    st.caption("The filtered CSV contains individual condition rows. Accuracy and ECE are fractions; NLL and entropy use natural logarithms.")
    st.download_button("Download filtered results", filtered.to_csv(index=False), "filtered_evaluation.csv", "text/csv")
    folder = root / "phase6"
    files = sorted(p for p in folder.glob("*") if p.suffix in {".csv",".png"})
    if files:
        asset = st.selectbox("Full research table or figure", files, format_func=lambda p: p.name)
        st.download_button("Download selected artifact", asset.read_bytes(), asset.name,
                           "text/csv" if asset.suffix == ".csv" else "image/png")
