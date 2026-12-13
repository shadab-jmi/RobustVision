# RobustVision v1.0.0

The benchmark covers 12 trained models, three seeds, clean CIFAR-10 and all 75 CIFAR-10-C conditions. Augmented ResNet-18 led on both clean and shifted images at 91.02% and 82.83% mean accuracy. All five Streamlit sections run locally. Benchmark tables, plots and the empirical report accompany the source.

## Running the release

This code-and-results release includes the implementation, aggregate figures, calibration records, benchmark CSVs, and technical report. Model weights, sample pixels and raw prediction arrays are excluded. The Overview, benchmark metrics and methodology work from a checkout. Live inference requires locally trained or privately restored checkpoints. See the [setup and reproduction instructions](README.md).

Custom uploads use local inference. To use official paired images, run python data.py --prepare followed by python prepare_demo.py in the project environment. The script recreates the 34 published test indices and checks their labels against the official data. Distribution of sample pixels and the selected failure-image figure is excluded. The public report contains aggregate plots.

## Attribution

LICENSE covers project-authored code the author has the right to license. Dataset pixels, third-party software and model weights are outside that grant. CIFAR-10 is credited to Krizhevsky, Nair and Hinton; see the [official dataset page](https://www.cs.toronto.edu/~kriz/cifar.html). The [CIFAR-10-C deposit](https://zenodo.org/records/2535967) credits Hendrycks and Dietterich and specifies CC BY 4.0. Users obtain the datasets directly from their sources.

Dependencies are installed separately under their own terms, including PyTorch, torchvision, NumPy, pandas and scikit-learn (BSD-family), Matplotlib (Matplotlib license), Pillow (HPND), PyYAML, Plotly and pytest (MIT), and Streamlit (Apache-2.0). Refer to each installed distribution for its full license and notices.
