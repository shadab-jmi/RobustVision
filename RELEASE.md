# RobustVision v1.0.0

The benchmark covers 12 trained models, three seeds, clean CIFAR-10 and all 75 CIFAR-10-C conditions. Augmented ResNet-18 led on both clean and shifted images at 91.02% and 82.83% mean accuracy. All five Streamlit sections run locally. Benchmark tables, plots and the empirical report accompany the source.

## Running the release

Inference weights are distributed as GitHub Release assets. See the [dashboard setup](README.md#live-inference) for downloads, verification and access to the original demonstration images.

## Attribution

LICENSE covers project-authored code the author has the right to license. Dataset pixels, third-party software and model weights are outside that grant. CIFAR-10 is credited to Krizhevsky, Nair and Hinton; see the [official dataset page](https://www.cs.toronto.edu/~kriz/cifar.html). The [CIFAR-10-C deposit](https://zenodo.org/records/2535967) credits Hendrycks and Dietterich and specifies CC BY 4.0. Users obtain the datasets directly from their sources.

Dependencies are installed separately under their own terms, including PyTorch, torchvision, NumPy, pandas and scikit-learn (BSD-family), Matplotlib (Matplotlib license), Pillow (HPND), PyYAML, Plotly and pytest (MIT), and Streamlit (Apache-2.0). Refer to each installed distribution for its full license and notices.
