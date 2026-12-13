# Phase 6 findings

The augmented ResNet-18 had the highest mean accuracy on both clean CIFAR-10 (91.02%) and CIFAR-10-C (82.83%). Each seed contributes one clean accuracy and an unweighted mean across the same 75 corruption and severity combinations. All conditions use the same 10,000 test examples in source order. Error bars in the accuracy comparisons show sample SD across seeds 42, 123 and 2026.

Augmentation increased mean corruption accuracy for the small CNN by 5.84 ± 0.42 percentage points, with a clean accuracy cost of 1.60 ± 0.12 points. For ResNet-18 it improved both clean accuracy (+5.93 ± 0.37 points) and corruption accuracy (+12.05 ± 0.27 points). These are within-seed differences. With standard training, ResNet-18 exceeded the CNN by 8.55 points on corruptions. With augmentation, that gap reached 14.76 points.

Validation-fitted temperature scaling reduced mean ECE and NLL on both datasets for each configuration. Standard ResNet-18 showed the largest reduction in mean shifted ECE, from 0.168 to 0.076, leaving a larger residual gap than on clean images (0.016). Scaling preserved every predicted class. The paired failure figure illustrates four clean-correct examples that became incorrect under Gaussian noise at severity 3, selected by highest original confidence in the incorrect prediction. Their selection illustrates a failure mode and cannot estimate its prevalence.

These comparisons cover three seeds, 20 epochs, CIFAR-10's ten classes and 15 predefined corruptions. The experiment measures the combined augmentation policy. Individual transforms, longer training schedules and semantic out-of-distribution inputs require separate experiments.

Run `python analyze.py` from the repository root using the project environment, imported epoch logs, local CIFAR data and validated Phase 5 outputs. The CSV tables contain seed means and sample SDs. Training curves show seed means. Reliability diagrams, confusion matrices, correctness-conditioned confidence and paired images use standard ResNet-18 at seed 42 and the predeclared Gaussian noise severity 3 comparison.
