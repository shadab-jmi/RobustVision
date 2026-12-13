# RobustVision

How much accuracy does a classifier lose when its input is corrupted, and how reliable is its confidence afterward? RobustVision compares a small CNN and a CIFAR-adapted ResNet-18 on clean CIFAR-10 and 75 CIFAR-10-C conditions. The Streamlit dashboard lets readers explore the same runs by architecture, training policy, seed and severity.

[Research report](results/research_report.pdf) · [Benchmark tables and figures](results/phase6/) · [Experiment configuration](config.yaml)
<!-- After deployment, add the verified live dashboard URL to the links above. -->

## Findings

| Model | Training policy | Clean accuracy | Corruption accuracy |
|---|---|---:|---:|
| Small CNN | Standard | 79.81 ± 0.28% | 62.23 ± 0.06% |
| Small CNN | Augmented | 78.21 ± 0.38% | 68.07 ± 0.48% |
| ResNet-18 | Standard | 85.09 ± 0.27% | 70.77 ± 0.05% |
| ResNet-18 | Augmented | **91.02 ± 0.15%** | **82.83 ± 0.27%** |

Each entry is the mean ± sample standard deviation across seeds 42, 123 and 2026. Corruption accuracy gives equal weight to fifteen corruption types at five severities. Augmentation improved ResNet-18's mean corruption accuracy by 12.05 percentage points. For the CNN it improved corruption accuracy by 5.84 points, with a 1.60-point drop on clean images.

Temperature scaling was fitted separately on each run's clean validation split. For standard ResNet-18, it reduced mean expected calibration error on corrupted images from 0.168 to 0.076 while preserving predicted classes. These results describe a single dataset and a fixed 20-epoch training budget.

![Accuracy by corruption severity for the four training configurations](results/phase6/severity.png)

## Run the dashboard

Use Python 3.14. From the repository root, create a virtual environment with `python -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1` on Windows or `source .venv/bin/activate` on macOS and Linux.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. For Community Cloud, select **shadab-jmi/RobustVision**, branch **main**, entrypoint **app.py** and Python **3.14**. Linux x86-64 installs CPU builds of PyTorch and Torchvision.

| Section | Available from a fresh checkout | Additional artifacts |
|---|---|---|
| Overview | Accuracy, variation across seeds and study coverage | None |
| Interactive Robustness Lab | Model, seed and image-source controls | A matching checkpoint for live predictions. Official sample comparisons also need the regenerated demo images. |
| Model Benchmark | Filtered metrics, severity plots, training curves and CSV exports | None |
| Calibration Lab | Calibration metrics and reliability diagnostics | The matching checkpoint and demo images enable original, fitted and manual sample probabilities. |
| Research & Methodology | Experimental design, limitations, figures and downloadable report | None |

### Live inference

Weights and dataset images are outside Git. A cloud deployment needs its own accessible copy of the required artifacts for live inference. Custom uploads require a checkpoint but do not require the CIFAR dataset.

- **Inference exports.** Place each available `<run_id>.pt` in `checkpoints/weights/`. The dashboard checks the SHA-256 against [the weight manifest](weights.csv) and loads the selected model on CPU.
- **Original training archives.** Verify the ZIP against [the artifact manifest](results/artifact_manifest.csv), then run `python colab_bundle.py path/to/archive.zip`. This restores the matching checkpoint in `checkpoints/colab-import/`.
- **Benchmark examples.** Run `python data.py --prepare` followed by `python prepare_demo.py` to regenerate the 34 selected test images and their corrupted counterparts from the official datasets. The app does not download CIFAR-10-C at startup.

## Reproduce the benchmark

Install `requirements.txt` in a research environment. For GPU training on Linux, replace the CPU PyTorch and Torchvision builds with matching CUDA builds (2.15.0 and 0.29.2) for your runtime. The frozen configuration uses 45,000 training images, 5,000 validation images and 10,000 test images per condition. To reproduce one run on a CUDA machine:

```sh
python data.py --prepare
python run_matrix.py --experiment R-A --seed 42
python evaluate.py --run R-A-seed42 --device cuda
```

Repeat for configurations `C-S`, `C-A`, `R-S` and `R-A` and the three seeds before running `python analyze.py`. Use a separate checkout for new experiments to preserve the published measurements. Colab and Kaggle notebooks are included for hosted GPU runs. For the automated checks, install `requirements.txt` and run `python -m pytest -q`. Tests that compare private artifacts require those files locally.

## Repository guide

| Path | Contents |
|---|---|
| `app.py`, `*_lab.py`, `model_benchmark.py`, `methodology.py` | Dashboard and experiment views |
| `data.py`, `models.py`, `train.py`, `run_matrix.py` | Dataset preparation, architectures and training |
| `evaluate.py`, `calibration.py`, `analyze.py` | Evaluation, temperature fitting and analysis |
| `results/training/`, `results/phase5/`, `results/phase6/` | Epoch logs, per-run evaluations and aggregate results |
| `demo/`, `prepare_demo.py` | Sample indices and reproducible image extraction |
| `tests/` | Data, model, metric and dashboard checks |

## Data and licensing

The MIT license covers project-authored code. Third-party libraries and datasets retain their own terms. The original images come from [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html). The corruption benchmark uses [CIFAR-10-C](https://zenodo.org/records/2535967) by Hendrycks and Dietterich. See the [license](LICENSE).
