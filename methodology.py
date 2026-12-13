import streamlit as st


def methodology(root):
    st.title("Research & Methodology")
    st.write("RobustVision measures how common image corruptions affect classification accuracy and the reliability of model confidence.")
    st.markdown("""
- How do a small CNN and ResNet-18 perform as corruption severity increases?
- Does training augmentation improve robustness, and what happens to clean accuracy?
- Does temperature scaling fitted on clean validation images improve calibration on clean and corrupted test images?
""")
    st.header("Data and experimental design")
    st.write("CIFAR-10 contains 32 × 32 RGB images in ten object classes. A fixed stratified split (split seed 42) assigns 45,000 images to training and 5,000 to validation. Clean evaluation uses the separate 10,000-image test set.")
    st.write("CIFAR-10-C applies 15 corruption types at five severities to those same test images. Each of the 75 shifted conditions retains the original labels and sample order. Every condition contributes equally to mean corruption accuracy.")
    st.subheader("Models and training policies")
    st.markdown("""
- **Small CNN.** Three convolutional blocks use 32, 64 and 128 channels, each followed by batch normalization, ReLU and max pooling. Global average pooling feeds a ten-class linear classifier.
- **CIFAR-adapted ResNet-18.** A 3 × 3 stride-one input convolution and omission of the initial max pool preserve spatial detail. The residual network produces ten logits.
- **Matched training.** Both models start from random initialization. Standard training uses fixed channel normalization. Augmented training adds random padded crops, horizontal flips, Gaussian noise and blur. Validation and test preprocessing are deterministic.
""")
    st.subheader("Training, selection and calibration")
    st.write("Each architecture and policy pair ran at seeds 42, 123 and 2026, for 12 runs. All used 20 epochs, batch size 128 and SGD with momentum 0.9 and weight decay 0.0005. The learning rate followed a cosine schedule from 0.05.")
    st.write("Highest validation accuracy selected each checkpoint, with lower validation negative log-likelihood breaking ties. One positive temperature per checkpoint minimized negative log-likelihood on the 5,000 clean validation logits. The same fitted value was applied to every test condition.")
    st.header("Reading the metrics")
    st.table([
        {"Metric": "Accuracy (%)", "Definition": "Percentage of images whose predicted class matches the label."},
        {"Metric": "Mean corruption accuracy (%)", "Definition": "Unweighted mean accuracy across the 75 shifted conditions within a run."},
        {"Metric": "Accuracy drop (pp)", "Definition": "Clean accuracy minus mean corruption accuracy, in percentage points."},
        {"Metric": "Expected calibration error (fraction)", "Definition": "Sample-weighted absolute gap between mean confidence and accuracy across 15 equal-width confidence bins."},
        {"Metric": "Negative log-likelihood (nats)", "Definition": "Mean negative natural logarithm of the probability assigned to the true class."},
        {"Metric": "Predictive entropy (nats)", "Definition": "Mean of −Σ p log p over images, with the sum taken over the ten classes."},
    ])
    st.caption("Comparisons pair configurations on the same seeds and conditions. Reported variability is the sample standard deviation across three training seeds.")
    st.subheader("Limitations")
    st.write("The study covers one small image dataset, three training seeds and a 20-epoch budget. The combined augmentation experiment cannot isolate the effect of an individual transform. The predefined corruptions preserve class identity, leaving semantic out-of-distribution detection untested. Residual calibration error persists under shift.")

    st.header("Research artifacts")
    report = root / "research_report.pdf"
    if report.is_file():
        st.download_button("Download research report (PDF)", report.read_bytes(), report.name, "application/pdf")
    else:
        st.warning("Restore results/research_report.pdf from the research release.")
    assets = [root.parent / "README.md", root.parent / "config.yaml", root / "run_manifest.csv",
              root / "artifact_manifest.csv", *sorted((root / "phase6").glob("*.csv")),
              *sorted((root / "phase6").glob("*.png"))]
    available = [path for path in assets if path.is_file()]
    if available:
        path = st.selectbox("Reproduction instructions, configuration, tables and figures", available,
                            format_func=lambda path: str(path.relative_to(root.parent).as_posix()))
        if path.suffix == ".png":
            st.image(str(path))
        mime = {".md":"text/markdown", ".yaml":"text/plain", ".csv":"text/csv", ".png":"image/png"}
        st.download_button("Download selected file", path.read_bytes(), path.name, mime[path.suffix])
    else:
        st.warning("Restore the README, configuration and results directory from the research release.")
    st.header("References")
    st.markdown("""
1. Krizhevsky (2009). [Learning Multiple Layers of Features from Tiny Images](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf)
2. Hendrycks and Dietterich (2019). [Benchmarking Neural Network Robustness to Common Corruptions and Perturbations](https://arxiv.org/abs/1903.12261)
3. He et al. (2016). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
4. Guo et al. (2017). [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html)
""")
