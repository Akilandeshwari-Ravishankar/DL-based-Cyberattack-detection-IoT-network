# Documentation — CICIoT2023 MLP study

This note is the companion to `CICIoT2023_MLP_Colab.ipynb`. It explains the dataset, the sampling rule, the model, the experiment protocol, and how to turn the notebook output into the course report. The report itself must stay within 8 pages.

## 1. Problem

IoT devices generate network traffic that is either normal or produced by an attack. The task is multiclass classification:

- **Input:** one row of numerical features extracted from a short window of packets.
- **Output:** one of 8 classes — `BENIGN` plus 7 attack categories.
- **Model:** a multi-layer perceptron (MLP). Each row is a feature vector, not an image and not a sequence, so a fully connected network is a direct fit to the course (perceptron, hidden layers, backpropagation).

The question the project answers is not “can deep learning detect attacks?” It is **which of the six chosen hyperparameters improves generalization on unseen traffic**.

## 2. Data source

| Item | Value |
| --- | --- |
| Dataset | CICIoT2023 |
| Authors | Neto, Dadkhah, Ferreira, Zohourian, Lu, Ghorbani |
| Paper | *CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment*, Sensors, 2023. https://doi.org/10.3390/s23135941 |
| Official page | https://www.unb.ca/cic/datasets/iotdataset-2023.html |
| Files used | Processed CSV feature files, not the raw pcaps |

The official portal serves the files after a short registration form. The notebook uses the public mirror of those same processed CSVs:

https://huggingface.co/datasets/bencorn/CIC-IoT-2023

Each attack is stored in its own folder. A file has **39 numeric columns and no label column**. The folder name is the raw attack. Those 39 columns are the input features named in the study guide (`Header_Length`, `Protocol Type`, `Time_To_Live`, `Rate`, TCP flags, protocol indicators, and packet-size statistics). The published full table has about 46.7 million rows. Training every hyperparameter configuration on that table is not feasible for the course, and the study guide asks for a stratified subset of about 300,000–500,000 rows.

### 2.1 From 34 attacks to 8 classes

The paper groups 33 attacks and benign traffic into 8 categories. The notebook uses that grouping.

| 8-class label | Raw attacks |
| --- | --- |
| BENIGN | BenignTraffic |
| DDoS | ICMP, UDP, TCP, PSHACK, SYN, RSTFIN, SynonymousIP floods; ICMP / UDP / ACK fragmentation; HTTP flood; SlowLoris |
| DoS | UDP, TCP, SYN, HTTP floods |
| Mirai | greeth, greip, udpplain |
| Spoofing | MITM-ArpSpoofing, DNS_Spoofing |
| Reconnaissance | Host discovery, OS scan, port scan, ping sweep, vulnerability scan |
| Web-based | SQL injection, command injection, backdoor, upload, XSS, browser hijacking |
| Brute Force | Dictionary brute force |

### 2.2 Why the subset is not a pure proportional draw

A 400,000-row sample that copies the original frequencies gives DDoS about 73% of the rows and leaves **Brute Force with about 100 rows** and **Web-based with about 200 rows**. After a 60/20/20 split, the test estimate of Macro F1 for those classes would be noise.

The subset therefore uses three rules, in order:

1. Every one of the 34 raw attacks receives up to 800 rows, so no attack disappears.
2. Small 8-class groups are raised to a floor: 8,000 rows for Spoofing, Reconnaissance, Web-based, and Brute Force; 10,000 for BENIGN; 20,000 for Mirai. DDoS and DoS have no extra floor.
3. The remaining budget is allocated in proportion to the frequencies published in Table 3 of Neto et al.

DDoS is still the majority class (about 62% of the subset, against about 73% in the full dataset). The subset is **stratified and still imbalanced**, but every class has enough rows for a validation score. Say this explicitly in the report. Do not claim that the class proportions are identical to the full 46.7 million rows.

Rows inside one attack are a random sample of a prefix of that attack’s CSV (up to 4× the quota, and never more than 160,000 rows read). Flood attacks are highly repetitive, so a prefix of one capture is a reasonable stand-in for that attack. It is not a uniform sample of every pcap file. That is a limitation, not a hidden step.

Scaling statistics are computed on the training split only. The sampler does not look at the label beyond choosing how many rows to keep, and it does not fit a scaler.

## 3. Split and preprocessing

| Split | Share | Role |
| --- | --- | --- |
| Train | 60% | Update the weights |
| Validation | 20% | Compare hyperparameters and early-stop |
| Test | 20% | One final evaluation, after the model is chosen |

Both splits are stratified on the 8-class label and use `random_state=42`. The same three sets are reused for every configuration. That is what makes the comparison fair.

Preprocessing, in order:

1. Parse features as numbers. Non-finite values (`inf`, missing) are dropped.
2. Map the 8 class names to indices `0..7` with a fixed order (see `CLASS_NAMES` in `iot_ids.py`).
3. Fit `StandardScaler` on the training matrix only. Transform validation and test with that scaler.
4. Constant features (standard deviation 0 on the training set) stay at 0 after scaling. They do not leak information and they do not produce `NaN`.

There is no class reweighting in the loss. Reweighting would be an extra modeling choice and would change every run, so it would no longer be possible to attribute a gain to dropout or to depth. Imbalance is handled by the **metrics**, not by the loss. You should be ready to discuss this choice: a weighted loss could raise recall on Web-based and Brute Force, and it might also hurt accuracy on DDoS. It was left out on purpose.

## 4. Model

An MLP of depth `L` and width `H`:

```
x → [Linear(H) → activation → Dropout(p)] × L → Linear(8) → logits
```

- The loss is `CrossEntropyLoss`. It combines log-softmax and negative log-likelihood. The module must output logits, not probabilities.
- `loss.backward()` is the backpropagation step. `optimizer.step()` applies either mini-batch SGD or Adam.
- SGD is plain mini-batch gradient descent: momentum is 0. If momentum were 0.9, the optimizer comparison would be “SGD with momentum versus Adam”, which is a different claim.
- Adam uses the library defaults (`betas=(0.9, 0.999)`).
- Dropout is applied only in `model.train()`. Metrics are computed in `model.eval()`, so the train/validation gap is not an artifact of random dropout masks.
- Weight decay is 0. Regularization under study is dropout, not L2.
- Batch size is 1024. It is fixed for every run.
- Maximum of 15 epochs. Early stopping watches validation Macro F1, with patience 3, and restores the weights of the best epoch.
- Leaky ReLU uses the PyTorch default negative slope, 0.01.

The baseline, which every one-factor comparison starts from, is:

| Hyperparameter | Baseline |
| --- | --- |
| Learning rate | 0.001 |
| Optimizer | Adam |
| Hidden layers | 2 |
| Neurons per layer | 128 |
| Dropout | 0.2 |
| Activation | ReLU |

## 5. The six hyperparameters

Full factorial search would be 3 × 2 × 3 × 4 × 4 × 3 = 864 trainings. The study guide asks for controlled experiments. The notebook changes **one factor at a time** around the baseline.

| Factor | Values | Runs besides the baseline |
| --- | --- | --- |
| Learning rate | 0.0001, 0.001, 0.01 | 0.0001 and 0.01 (Adam) |
| Optimizer | SGD, Adam | SGD at learning rate 0.001 |
| Hidden layers | 1, 2, 3 | 1 and 3 |
| Neurons | 64, 128, 256, 512 | 64, 256, 512 |
| Dropout | 0, 0.2, 0.3, 0.5 | 0, 0.3, 0.5 |
| Activation | ReLU, Tanh, Leaky ReLU | Tanh and Leaky ReLU |

That is 14 trainings, including the baseline once.

Two extra runs train SGD at 0.0001 and at 0.01. A good learning rate for Adam is often a bad one for SGD, so the one-factor optimizer comparison at 0.001 can be misleading on its own. These two runs are labeled `interaction`. They do not enter the one-factor bar charts. They can still be selected if their validation Macro F1 is the best overall.

After the one-factor runs, the notebook builds a **combined** configuration: for each factor, it keeps the value with the best validation Macro F1 on that factor’s slice, then trains that combination if it was not trained already. The selected model is the trained configuration with the highest validation Macro F1. Ties break on validation MCC.

This protocol can miss interactions (for example depth × width). The report should say so. The combined run is a partial check, not a proof that the factors are independent.

## 6. The six metrics

The classes are imbalanced, so accuracy mostly describes DDoS. Macro averages compute the score on each class, then take the unweighted mean.

| Metric | What it answers |
| --- | --- |
| Accuracy | Fraction of rows that are correct. Dominated by DDoS and DoS. |
| False alarm rate (FAR) | Fraction of truly benign samples predicted as any attack: 1 minus benign recall. Lower is better. |
| Macro precision | Mean precision. Low when the model raises many false alarms on some class. |
| Macro recall | Mean recall. Low when attacks of some class are missed. In security, a miss is costly. |
| Macro F1 | Harmonic mean of precision and recall, then averaged across classes. **This is the selection metric.** |
| MCC | Correlation between the true labels and the predicted labels, in `[-1, 1]`. It stays informative when the table is imbalanced. |

Historical CSVs retain Balanced Accuracy (equal to Macro Recall here); new runs replace it with FAR. Test FAR is also derived in the separate archived FAR table from benign recall.

The confusion matrix is an extra diagnostic. It is not one of the six metrics. Use it to say which classes are confused (DDoS versus DoS is the likely pair: both are floods and share many features).

## 7. What a good discussion looks like

For each factor, the notebook saves a bar chart of validation Macro F1. In the report, do not only name the winner. Say what the pattern means:

- **Learning rate.** 0.01 can make the loss oscillate or diverge (validation F1 stays near the majority-class baseline). 0.0001 often learns, but may still be improving when early stopping ends. 0.001 is the usual stable region for Adam.
- **Optimizer.** Adam adapts the step per coordinate and is often faster on this kind of tabular network. SGD can match it when the learning rate is retuned. Use the interaction runs to support or reject that sentence with your own numbers.
- **Depth.** One hidden layer may underfit (train and validation F1 both low). Three layers may overfit (train F1 rises, validation F1 does not). The learning curves are the evidence, not the depth number alone.
- **Width.** Wider layers increase capacity. If 512 is no better than 128 on the validation set, the extra weights are not buying generalization.
- **Dropout.** Dropout 0 is the unregularized reference. If the train/validation F1 gap shrinks at 0.2 or 0.3 while validation F1 stays high, dropout is helping. Dropout 0.5 can underfit a network that is only two layers wide.
- **Activation.** ReLU is the default because it reduces vanishing gradients compared with Tanh. Tanh squashes every hidden unit to `(-1, 1)`. Leaky ReLU keeps a small gradient for negative pre-activations. Report which one actually won; do not repeat the textbook if your table disagrees.

Also report the train Macro F1 of the selected epoch next to the validation Macro F1. A large gap is overfitting. A small gap with a low score is underfitting.

Then one paragraph on the test set: the six numbers, the classes the model misses, and whether the test Macro F1 is close to the validation Macro F1. A large drop means the selected model was lucky on the validation split.

## 8. How the code is organized

`iot_ids.py` is the file to be able to walk through in the oral.

| Piece | What to be able to say |
| --- | --- |
| `MLP` | Linear layer, nonlinearity, dropout, logits |
| `train_model` | Forward, cross-entropy, `backward`, optimizer step, early stopping on validation Macro F1 |
| `compute_metrics` | Why macro averaging, why MCC |
| `experiment_grid` | Why one factor at a time, what the baseline is |
| `combined_config` | Best value per slice, then one extra training |
| Notebook split cell | Why the scaler is fit on train only |

`prepare_subset.py` is the sampling code. You should be able to explain the three sampling rules without reading the file line by line.

## 9. Report outline (8 pages maximum)

1. **Problem and dataset** (about 1 page). Task, 8 classes, why an MLP, citation of Neto et al., subset size and the sampling rule. One table of class counts.
2. **Protocol** (about 1.5 pages). Split, scaler, fixed choices (loss, batch size, epochs, patience), the six hyperparameters and the six metrics, why Macro F1 is the selection score.
3. **Results** (about 3 pages). One table of all runs. One figure per factor, or a compact multi-panel figure. Learning curves of the selected model. Test confusion matrix.
4. **Discussion** (about 1.5 pages). What each factor did, overfitting versus underfitting, DDoS/DoS confusion, limits of one-factor search, no class weights.
5. **Conclusion** (half a page). The selected configuration and the test metrics, in one paragraph.

Figures and the references count toward the 8 pages. `RESULTS_DIR/experiment_summary.md` is a draft of sections 3 and 4. Rewrite it in your own sentences. Do not paste the notebook.

## 10. Questions worth preparing for the oral

- Why is accuracy a weak selection metric on this dataset?
- Why is the test set not used to choose the learning rate?
- What is the difference between SGD as implemented here and Adam?
- What does dropout change at train time, and why are metrics computed in eval mode?
- Why can a deeper MLP get a worse validation F1?
- Why were minority classes oversampled relative to the original 46.7 million rows, and what bias does that introduce?
- Which attack categories does the confusion matrix mix up, and why is that plausible from the features?
- If you could add one experiment, what would it be? A reasonable answer: class-weighted loss, or a small grid of learning rate × optimizer, or a non-MLP baseline (logistic regression) to show what the hidden layers are worth.

## 11. References

- Neto, E. C. P., Dadkhah, S., Ferreira, R., Zohourian, A., Lu, R., Ghorbani, A. A. (2023). CICIoT2023: A real-time dataset and benchmark for large-scale attacks in IoT environment. *Sensors*, 23(13), 5941. https://doi.org/10.3390/s23135941
- Canadian Institute for Cybersecurity. CIC IoT Dataset 2023. https://www.unb.ca/cic/datasets/iotdataset-2023.html
- Course project brief: *Deep Learning Project — What is the best model for my problem?* (October 27, 2026).
- Course study guide: *Deep Learning-Based Detection of Cyberattacks in IoT Networks*.
