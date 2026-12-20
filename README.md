# Deep Learning-Based Detection of Cyberattacks in IoT Networks using CIC-IoT-2023 dataset

[![Dataset](https://img.shields.io/badge/Dataset-CIC--IoT--2023-blue)](https://huggingface.co/datasets/bencorn/CIC-IoT-2023)
[![Framework](https://img.shields.io/badge/Task-Multi--class%20Classification-green)]()
[![Institution](https://img.shields.io/badge/Institution-CentraleSupélec-red)]()

**Authors:** Jana Yassin, Thi Diem Quynh Vu, Akilandeshwari Ravishankar  
**Institution:** CentraleSupélec (Deep Learning Project)

---

## 📌 Overview

This repository investigates deep learning approaches for detecting cyberattacks in Internet of Things (IoT) network traffic using the **CIC-IoT-2023** dataset. We formulate intrusion detection as an 8-class tabular classification problem (benign traffic + 7 attack categories) using 39 numerical traffic features.

We address three core research questions:
1. **How do optimisation, model capacity, and regularisation affect MLP performance?**
2. **Can multi-head self-attention improve classification beyond a well-tuned MLP?**
3. **Do the improvements in classification justify the additional computational cost?**

Due to severe class imbalance in IoT traffic, models are evaluated and selected using **Macro F1** rather than overall accuracy.

---

## 📊 Dataset & Preprocessing

We use the CSV files from the public [CIC-IoT-2023 Hugging Face mirror](https://huggingface.co/datasets/bencorn/CIC-IoT-2023), collected from 105 real IoT devices across 34 raw labels (33 attacks + benign).

### Quota Sampling Strategy
Because the full dataset contains ~46.7M rows and rare attacks (Web-based, Brute Force) represent < 0.1%, we construct a balanced-yet-realistic subset of **399,996 rows** with **39 numerical features**:
1. Each of the 34 raw labels initially receives up to 800 rows.
2. Minority categories are raised to minimum quotas: **20,000** for Mirai, **10,000** for Benign, and **8,000** each for Spoofing, Reconnaissance, Web-based, and Brute Force.
3. Remaining rows are allocated proportionally to their published frequencies so DDoS remains the dominant class.
4. Rows with missing or infinite values are dropped, shuffled, and mapped into 8 classes.

### Class Distribution

| Class | Subset Rows | Subset (%) | Full Data (%) |
| :--- | :---: | :---: | :---: |
| **DDoS** | 246,320 | 61.58% | 72.79% |
| **DoS** | 59,557 | 14.89% | 17.33% |
| **Mirai** | 38,347 | 9.59% | 5.64% |
| **Benign** | 17,650 | 4.41% | 2.35% |
| **Spoofing** | 11,389 | 2.85% | 1.04% |
| **Reconnaissance** | 10,469 | 2.62% | 0.76% |
| **Web-based** | 8,173 | 2.04% | 0.05% |
| **Brute Force** | 8,091 | 2.02% | 0.03% |
| **Total** | **399,996** | **100.00%** | **100.00%** |

### Splitting & Standardisation
- **Split:** Stratified **60% / 20% / 20%** using random seed `42`:
  - Training: `239,997` rows
  - Validation: `79,999` rows
  - Test: `80,000` rows (held out strictly for final evaluation)
- **Scaling:** Zero mean and unit variance (`StandardScaler`), fit **only** on the training set to prevent data leakage. Before scaling, feature standard deviations spanned $6.92 \times 10^{-4}$ to $5.87 \times 10^{5}$; after scaling, all lie between `0.999` and `1.001`.

---

## 🧠 Model Architectures

### 1. Multi-Layer Perceptron (MLP) Baseline & Tuned Model
- Takes 39 standardised features through equal-width hidden layers (`Linear` $\rightarrow$ `Activation` $\rightarrow$ optional `Dropout`) and a final `Linear(8)` output head.
- **Baseline:** 2 hidden layers × 128 neurons, ReLU, dropout `0.2`, Adam, lr `1e-3`.
- **Selected Tuned MLP:** 3 hidden layers × 512 neurons, ReLU, dropout `0`, Adam, lr `1e-3` (`549,896` parameters).

### 2. Self-Attention + MLP Architecture
Each of the 39 input features is embedded into a 32-dimensional token (`[B, 39, 32]`) and passed through $N \in \{1, 2\}$ multi-head self-attention blocks:
- **Attention:** 4 heads ($d_k = 8$), attention dropout `0.1`, residual connection, and `LayerNorm` (no positional encoding and no internal feed-forward layer).
- **Aggregation:** Mean pooling across the 39 tokens (`[B, 32]`).
- **Classification Head:** 3 × `Linear(512)` + `ReLU` $\rightarrow$ `Linear(8)`.
- **Control Model (`Embedding + pooling`):** Identical pipeline with 0 attention blocks to isolate the effect of self-attention.

### Training Setup
- **Loss:** Cross-entropy (no weight decay)
- **Batch Size:** `1024`
- **Epochs:** Up to `15` (early stopping with patience `3` on validation Macro F1); `50` epochs used in the convergence study.
- **Multi-seed Validation:** Seeds `42`, `123`, and `2026` on the fixed split.
- **Hardware:** Tesla T4 GPU (Google Colab).

---

## 🔬 Experimental Results

### Stage A: MLP Hyperparameter Study (Seed 42, Validation Set)
Tested one change at a time relative to the baseline (plus extra SGD learning rates and the combined model):

| Run | Macro F1 | MCC | Accuracy | Best Epoch |
| :--- | :---: | :---: | :---: | :---: |
| **Combined (`3×512`, no dropout)** | **0.7123** | **0.7667** | **0.8665** | 15 |
| 512 neurons | 0.7057 | 0.7652 | 0.8656 | 13 |
| 256 neurons | 0.6995 | 0.7627 | 0.8642 | 14 |
| Dropout 0 | 0.6936 | 0.7603 | 0.8629 | 15 |
| 3 hidden layers | 0.6929 | 0.7608 | 0.8631 | 15 |
| **Baseline** | 0.6904 | 0.7598 | 0.8625 | 15 |
| Leaky ReLU | 0.6885 | 0.7589 | 0.8620 | 15 |
| tanh | 0.6835 | 0.7551 | 0.8601 | 15 |
| Learning rate 0.01 | 0.6833 | 0.7571 | 0.8609 | 9 |
| Dropout 0.3 | 0.6803 | 0.7567 | 0.8607 | 15 |
| 1 hidden layer | 0.6742 | 0.7541 | 0.8593 | 15 |
| 64 neurons | 0.6663 | 0.7512 | 0.8577 | 14 |
| Dropout 0.5 | 0.6620 | 0.7506 | 0.8573 | 15 |
| Learning rate 0.0001 | 0.6256 | 0.7345 | 0.8483 | 15 |
| SGD, lr 0.01 | 0.5237 | 0.6757 | 0.8155 | 15 |
| SGD, lr 0.0001 | 0.1239 | 0.1295 | 0.6062 | 7 |
| SGD, lr 0.001 | 0.1050 | 0.0607 | 0.6170 | 1 |

**Extended MLP Insights:**
- **Convergence (50 epochs):** Adam (`1e-3`) reaches `0.7106` Macro F1 (vs. `0.6616` for `1e-4`), showing longer training can rival a larger network. SGD improves slowly (`0.5917` at `1e-2`, `0.3781` at `1e-3`).
- **Width vs. Dropout:** Strong dropout (`0.5`) hurts narrow networks much more than wide ones (`-6.65` pts at width 64 vs. `-1.29` pts at width 512). No dropout performed best at every width tested.
- **Parameter-Matched Depth:** With ~22.7k parameters, `1×472` (`0.6917`) and `2×128` (`0.6904`) outperformed `3×95` (`0.6821`).
- **Activations (3 seeds):** ReLU (`0.6858 ± 0.0041`) and Leaky ReLU (`0.6860 ± 0.0024`) are nearly identical; tanh is slightly lower (`0.6815 ± 0.0019`).

### Stage B: Architecture Comparison (Validation, 3 Seeds)

| Model | Parameters | Val Macro F1 (Mean ± SD) |
| :--- | :---: | :---: |
| **MLP (3×512)** | 549,896 | $0.7111 \pm 0.0020$ |
| **Embedding + pooling (0 blocks)** | 548,808 | $0.6686 \pm 0.0164$ |
| **Attention (1 block)** | 553,096 | $0.7152 \pm 0.0058$ |
| **Attention (2 blocks)** | 557,384 | **$0.7231 \pm 0.0059$** |

Adding two self-attention blocks adds only `7,488` parameters (`+1.36%`) while improving validation Macro F1 by **+1.20 percentage points** on average across all three seeds.

---

## 🏆 Final Test Results (Seed 42)

### Overall Metrics

| Metric | Tuned MLP | Attention (2 blocks) |
| :--- | :---: | :---: |
| **Accuracy** | 0.8662 | **0.8684** |
| **False Alarm Rate (FAR)** | 0.2127 | **0.1592** |
| **Macro Precision** | 0.7333 | **0.7577** |
| **Macro Recall** | 0.6969 | **0.7009** |
| **Macro F1** | 0.7094 | **0.7178** |
| **MCC** | 0.7661 | **0.7701** |

### Per-Class Test Performance

| Class | Support | MLP (P / R / F1) | Attention 2-block (P / R / F1) |
| :--- | :---: | :---: | :---: |
| **Benign** | 3,530 | 0.650 / 0.787 / 0.712 | 0.629 / 0.841 / **0.719** |
| **DDoS** | 49,264 | 0.900 / 0.971 / **0.935** | 0.895 / 0.977 / 0.934 |
| **DoS** | 11,912 | 0.825 / 0.557 / **0.665** | 0.850 / 0.527 / 0.650 |
| **Reconnaissance** | 2,094 | 0.595 / 0.457 / **0.517** | 0.614 / 0.442 / 0.514 |
| **Web-based** | 1,635 | 0.508 / 0.517 / **0.513** | 0.520 / 0.491 / 0.505 |
| **Brute Force** | 1,618 | 0.599 / 0.536 / 0.566 | 0.705 / 0.475 / **0.568** |
| **Spoofing** | 2,278 | 0.789 / 0.752 / 0.770 | 0.850 / 0.859 / **0.855** |
| **Mirai** | 7,669 | 0.999 / 0.998 / **0.998** | 0.999 / 0.995 / 0.997 |

---

## ⚡ Computational Efficiency (Tesla T4 GPU)

| Model | Total Fitting Time (s) | Training Time / Epoch (s) | Median Latency (Batch = 1) | Throughput (Batch = 1024) |
| :--- | :---: | :---: | :---: | :---: |
| **MLP (3×512)** | **81.8 s** | **2.25 s** | **0.161 ms** | **~1.41M samples/s** |
| **Embedding + pooling** | 71.0 s | — | 0.304 ms | — |
| **Attention (1 block)** | 116.4 s | — | 0.621 ms | — |
| **Attention (2 blocks)** | 134.8 s (+65%) | 5.49 s (2.44×) | 0.939 ms (**5.82×**) | ~229K samples/s |

*Self-attention complexity scales as $\mathcal{O}(Td^2 + T^2d)$ with $T=39$ tokens and $d=32$ embedding dimensions.*

---

## 💡 Key Takeaways & Limitations

- **When to use Attention:** Improves Macro F1 (`+0.0084` on test), lowers FAR from `21.27%` to `15.92%`, and substantially boosts **Spoofing** detection (`0.770` $\rightarrow$ `0.855` F1).
- **When to use MLP:** Ideal for latency-sensitive or edge IoT deployments, running **5.8× faster** at single-sample inference with minimal loss in overall accuracy.
- **Persistent Error Modes:**
  - `47%` of DoS samples are misclassified as DDoS by the attention model (`44%` by MLP), likely because single-window features lack multi-source context.
  - Rare classes (**Reconnaissance**, **Web-based**, **Brute Force**) are frequently misclassified as benign and remain difficult without targeted techniques.
- **Limitations:** Most hyperparameter runs and final test metrics use a single seed (`42`); row-level stratified splitting may allow correlated packets from the same capture across train/test splits; GPU timings reflect forward passes only, not full packet-capture pipelines.

### Future Work
- Class-weighted loss or focal loss for rare attack categories.
- Capture-level data splitting to better measure real-world generalisation.
- Multi-seed test evaluation and longer temporal traffic histories.

---
  
## 📚 References

1. E. C. P. Neto et al., *"CICIoT2023: A real-time dataset and benchmark for large-scale attacks in IoT environment,"* Sensors, vol. 23, no. 13, p. 5941, 2023.
2. Y. Gorishniy et al., *"Revisiting deep learning models for tabular data,"* NeurIPS, vol. 34, pp. 18932–18943, 2021.
3. A. Vaswani et al., *"Attention is all you need,"* NeurIPS, vol. 30, 2017.
4. S.-M. Tseng, Y.-Q. Wang, and Y.-C. Wang, *"Multi-class intrusion detection based on transformer for IoT networks using CIC-IoT-2023 dataset,"* Future Internet, vol. 16, no. 8, p. 284, 2024.
5. A. Eltaief, *"Confirmatory evaluation of compact feature subsets for IoT intrusion detection with data leakage controls on CICIoT2023 and replication on CICIOMT2024,"* Discover Internet of Things, vol. 6, Art. no. 298, 2026.
6. bencorn, *"CIC-IoT-2023,"* Hugging Face dataset: https://huggingface.co/datasets/bencorn/CIC-IoT-2023
7. D. P. Kingma and J. Ba, *"Adam: A method for stochastic optimization,"* ICLR, 2015.
8. N. Srivastava et al., *"Dropout: A simple way to prevent neural networks from overfitting,"* JMLR, vol. 15, pp. 1929–1958, 2014.
9. X. Glorot and Y. Bengio, *"Understanding the difficulty of training deep feedforward neural networks,"* AISTATS, vol. 9, pp. 249–256, 2010.
