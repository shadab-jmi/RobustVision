import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def sample_demo(root, config, seed):
    from robustness_lab import CORRUPTIONS, describe, distribution, sample_images, sample_logits

    manifest = json.loads((root.parent / "demo/manifest.json").read_text())
    classes = manifest["classes"]
    pos = st.selectbox("CIFAR-10 test sample", range(len(manifest["indices"])),
                       format_func=lambda i: f"#{manifest['indices'][i]} · {classes[manifest['labels'][i]]}")
    condition = st.selectbox("Image condition", ["clean", *CORRUPTIONS])
    level = st.slider("Corruption severity", 1, 5, 3) if condition != "clean" else 0
    image = sample_images(pos, condition, level)[-1]
    with st.spinner("Computing sample logits on CPU…"):
        logits, fitted = sample_logits(config, seed, [image])
    st.image(image, width=150, caption=f"Test #{manifest['indices'][pos]} · {condition} · true class {classes[manifest['labels'][pos]]}")
    st.write(f"Validation-fitted temperature **{fitted:.8f}**")
    key = f"manual-T-{config}-{seed}"
    if st.button("Reset to fitted temperature"):
        st.session_state[key] = fitted
    manual = st.slider("Manual temperature · sample only", min(0.1, fitted), max(5.0, fitted),
                       value=fitted, step=0.01, format="%.4f", key=key)
    chart = go.Figure()
    rows = []
    for label, temperature in [("Original", 1.0), ("Validation-fitted", fitted), ("Manual", manual)]:
        prob = distribution(logits, temperature)[0]
        if prob.argmax() != logits.argmax().item():
            raise ValueError("Numerical tie changed the reported class; comparison unavailable.")
        predicted, confidence, entropy = describe(prob, classes)
        rows.append({"Setting": label, "Temperature": temperature, "Predicted class": predicted,
                     "Confidence (%)": confidence * 100, "Entropy (nats)": entropy})
        chart.add_bar(name=label, x=classes, y=prob.tolist())
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    chart.update_layout(barmode="group", yaxis=dict(title="Class probability", range=[0,1], tickformat=".0%"))
    st.plotly_chart(chart)
    st.caption("All three settings preserve the sample’s predicted class. High confidence can still accompany an incorrect prediction.")


def calibration_lab(root, configs, table):
    st.title("Calibration Lab")
    a, b = st.columns(2)
    config = a.selectbox("Model configuration", list(configs), index=3, format_func=configs.get)
    seed = b.selectbox("Run seed", [42,123,2026])
    st.header("Sample probabilities")
    try:
        sample_demo(root, config, seed)
    except ModuleNotFoundError as error:
        st.warning(f"Install requirements.txt for live CPU inference. Missing dependency: {error.name}")
    except (OSError, ValueError, KeyError) as error:
        st.warning(f"Restore the matching checkpoint, calibration.json and locally generated demo files for live inference. {error}")

    st.header("Calibration benchmark")
    rid = f"{config}-seed{seed}"
    try:
        rows = table(root / "phase5" / rid / "evaluation.csv")
        pairs = rows.groupby(["corruption","severity"]).calibrated.agg(list)
        shifted = set(rows.loc[rows.severity.gt(0), "corruption"])
        grid = {("clean", 0)} | {(c, i) for c in shifted for i in range(1, 6)}
        if (len(shifted) != 15 or set(pairs.index) != grid or not rows.run_id.eq(rid).all()
                or not rows.sample_count.eq(10000).all() or not all(sorted(p) == [False,True] for p in pairs)):
            raise ValueError(f"Incomplete original and calibrated condition pairs for {rid}")
        summary = rows.groupby(["dataset","calibrated"])[["ece","nll","mean_entropy"]].mean().reset_index()
        summary["calibrated"] = summary.calibrated.map({True:"Validation-fitted",False:"Original"})
        st.dataframe(summary.rename(columns={"dataset":"Dataset","calibrated":"Setting","ece":"ECE (fraction)",
                    "nll":"NLL (nats)","mean_entropy":"Mean entropy (nats)"}), hide_index=True)
        st.caption(f"{rid} · 10,000 examples per condition. CIFAR-10-C equally weights 75 condition metrics. ECE uses 15 equal-width confidence bins.")
    except (OSError, ValueError, KeyError) as error:
        st.warning(f"Restore the verified evaluation.csv for {rid}. {error}")
    st.subheader("Reliability under shift")
    st.write("Clean-validation scaling can reduce calibration error while leaving residual error on corrupted images.")
    figure = root / "phase6/diagnostics.png"
    if figure.is_file():
        st.image(str(figure), caption="Fixed diagnostic · standard ResNet-18, seed 42. Left column: original and scaled reliability on clean CIFAR-10 and Gaussian noise severity 3 (10,000 images each).")
    else:
        st.warning("Restore results/phase6/diagnostics.png from the research release.")
