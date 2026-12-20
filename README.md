# Deep Learning-Based Cyberattack Detection in IoT Networks

**Authors:** Jana Yassin, Thi Diem Quynh Vu, Akilandeshwari Ravishankar  
**Institution:** CentraleSupélec – Université Paris-Saclay  
**Course:** Deep Learning, 2026–2027

## 1. Project Overview

This project investigates deep learning methods for detecting
cyberattacks in IoT networks using the CICIoT2023 dataset.

The study addresses three main questions:

- How do optimization, model capacity, and regularization affect
  MLP performance?
- Can feature-level self-attention improve a well-tuned MLP?
- Do the performance gains justify the additional computational cost?

The project consists of an initial hyperparameter study followed by
a series of extended experiments designed to better understand the
observed results.

## 2. Dataset and Experimental Setup

The dataset is obtained from the public
[CICIoT2023 Hugging Face repository](https://huggingface.co/datasets/bencorn/CIC-IoT-2023).

The supplied subset contains:

- 399,996 samples.
- 39 numerical input features.
- 8 classes: benign traffic and 7 attack categories.
- Stratified 60/20/20 training, validation, and test splits.
- A fixed data-splitting seed of 42.

Standardization is fitted on the training set only and then applied
to the validation and test sets.

Models are trained using cross-entropy loss. Validation Macro F1 is
the primary model selection metric due to the imbalanced class
distribution.

The dataset subset is included in the repository, so no additional
data download is required.

## 3. Experiments

### Original experiments

The original study investigates six hyperparameters:

- Learning rate
- Optimizer
- Number of hidden layers
- Number of neurons per layer
- Dropout
- Activation function

A one-factor-at-a-time (OFAT) approach is used to study their
individual effects. Additional learning rate–optimizer combinations
are tested, followed by a combined configuration.

The selected MLP is then compared with models containing one or
two self-attention blocks. Model selection is performed on the
validation set before final test evaluation.

### Extended experiments

| Experiment | Objective |
|---|---|
| Extended convergence | Study optimizer behaviour over a longer training budget |
| Width–dropout interaction | Investigate the relationship between model capacity and regularization |
| Parameter-matched depth | Compare network depth under a similar parameter budget |
| Multi-seed activation comparison | Assess the stability of activation-function results |
| Architecture ablation | Isolate the contribution of self-attention |
| Computational efficiency | Compare training time, inference latency, and throughput |
| Gradient analysis | Examine gradient propagation across hidden layers |

Activation and architecture comparisons are repeated using three
random seeds: 42, 123, and 2026, while keeping the data split fixed.

The extended experiments use validation data for performance
comparisons.

## 4. Main Results

### Final test performance (seed 42)

| Metric | MLP | MLP + 2 Attention Blocks |
|---|---:|---:|
| Accuracy | 0.8662 | 0.8684 |
| Macro Precision | 0.7333 | 0.7577 |
| Macro Recall | 0.6969 | 0.7009 |
| Macro F1 | 0.7094 | 0.7178 |
| MCC | 0.7661 | 0.7701 |
| False Alarm Rate | 0.2127 | 0.1592 |

### Architecture comparison (three seeds, validation set)

| Model | Macro F1 (mean ± SD) | Inference latency |
|---|---:|---:|
| MLP | 0.7111 ± 0.0020 | 0.161 ms |
| Embedding + pooling | 0.6686 ± 0.0164 | 0.304 ms |
| MLP + 1 Attention | 0.7152 ± 0.0058 | 0.621 ms |
| MLP + 2 Attention | 0.7231 ± 0.0059 | 0.939 ms |

Inference latency is reported as the mean of per-run median
single-sample forward-pass times, measured on a Tesla T4 GPU.

The two-block attention model achieves the highest mean validation
Macro F1 and reduces the false alarm rate on the test set. However,
it introduces additional computational cost. The standard MLP
remains preferable when inference latency is the main constraint.

## 5. Repository Structure

```text
.
├── CICIoT2023_MLP_Colab.ipynb
├── Extended_Experiments.ipynb
├── iot_ids.py
├── extended_experiments.py
├── prepare_subset.py
├── plot_experiments.py
├── requirements.txt
├── DOCUMENTATION.md
├── VALIDATION.md
├── data/
├── original/
└── results/
```

Both notebooks share the same model implementations, evaluation
metrics, and training utilities through `iot_ids.py`.

The extended experiments additionally use an instrumented training
loop to measure computational performance and gradient statistics.

## 6. Installation and Execution

### Google Colab

1. Download or clone the repository.
2. Upload the project folder to Google Drive.
3. Open the desired notebook in Google Colab.
4. Select a GPU runtime.
5. Set `PROJECT_DIR` in the setup cell to the project folder.
6. Run the notebook.

| Notebook | Purpose |
|---|---|
| `CICIoT2023_MLP_Colab.ipynb` | Original hyperparameter study and final test evaluation |
| `Extended_Experiments.ipynb` | Additional experiments and computational analysis |

The two notebooks can be executed independently.

Set `QUICK_CHECK=True` for a reduced-budget pipeline check.
Quick-check results are not used in the report.

### Local execution

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the extended experiments:

```bash
python extended_experiments.py --groups extended factorial matched seeds architecture gradients
```

Regenerate extended figures from a new completed run:

```bash
python plot_experiments.py --output results/extended_rerun
```

## 7. Saved Results and Reproducibility

The repository includes experimental results, learning curves,
model checkpoints, timing measurements, and run metadata.

| Directory | Contents |
|---|---|
| `original/results/` | Original hyperparameter and final test results |
| `results/full/` | Extended GPU experiment results |
| `results/archived_figures/` | Figures derived from the original experiments |
| `original/historical_source.zip` | Historical source versions for exact provenance |

New experiments are saved in separate directories to preserve the
results reported in the study.

Historical experiment files retain Balanced Accuracy, while the
current implementation reports False Alarm Rate (FAR) instead.

The final test FAR values are derived from the saved benign-class
recall and are available in
`original/results/test_metrics_comparison_far.csv`.

The checks performed on the unified source package are documented
in `VALIDATION.md`.

## 8. Limitations

- Most hyperparameter configurations are evaluated using one
  random seed.
- Row-level stratified splitting does not guarantee independence
  between samples from the same traffic capture.
- The sampled class distribution differs from that of the
  full CICIoT2023 dataset.
- Inference measurements represent model forward-pass latency,
  not end-to-end intrusion detection latency.

Future work could investigate capture-level splitting, class-weighted
loss functions, multi-seed test evaluation, and deployment on
resource-constrained devices.

## 9. References

- Neto et al., "CICIoT2023: A Real-Time Dataset and Benchmark
  for Large-Scale Attacks in IoT Environment," Sensors, 2023.
- Gorishniy et al., "Revisiting Deep Learning Models for Tabular
  Data," NeurIPS, 2021.
- Vaswani et al., "Attention Is All You Need," NeurIPS, 2017.
