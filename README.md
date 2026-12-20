# CICIoT2023 — Unified course project

The two notebooks share a single active `iot_ids.py`: models, training functions, optimizer, six evaluation metrics, and hyperparameter configurations. The supplied dataset contains 399,996 records, 39 numerical features, eight classes, a fixed stratified 60/20/20 split (seed 42), and a scaler fitted on training only. No data re-download is required.

## Run one notebook independently

Extract `IoT_Cyberattack_Unified.zip` to a new folder (do not overlay the old folder). For Google Colab, upload the extracted folder or ZIP to MyDrive, select a GPU runtime, and open one of the notebooks at the root.

| Notebook | What it runs | Default outputs |
|---|---|---|
| `CICIoT2023_MLP_Colab.ipynb` | Original OFAT study, combined configuration, MLP/attention selection and final test | `results/main_rerun_<timestamp>/` |
| `Extended_Experiments.ipynb` | Convergence, width/dropout, depth matching, seeds, architecture ablation, timing, gradients | `results/extended_rerun/` |

Run each notebook in a fresh kernel. Set `PROJECT_DIR` in the setup cell if the extracted folder is not the local notebook working directory or `MyDrive/IoT_Cyberattack_Unified`. Each notebook prints the shared module path and its own output directory.

- **Original study only:** Run all cells of the first notebook. No extended groups are invoked.
- **Extended study only:** Run setup and the experiment groups of interest in the second notebook. It uses the frozen selected MLP configuration from the original archived results; it does not depend on running the first notebook.
- For a pipeline check, set `QUICK_CHECK=True` before setup. Quick results are not scientific results. The notebooks use separate output names/budgets.
- Original-study outputs are written to a new timestamped folder (or unique `main_...` name); no reuse of existing folders.
- Extended runs resume only with matching metadata. For changed hardware/software/source, choose a new `RUN_NAME` beginning with `extended_`.

## Local command line

Install dependencies and launch the notebook in Jupyter or run just the extended CLI:

```bash
pip install -r requirements.txt
python extended_experiments.py --groups extended factorial matched seeds architecture gradients
# Optional original OFAT reproduction with extended instrumentation:
python extended_experiments.py --groups ofat --output results/extended_ofat
# Quick checks:
python extended_experiments.py --quick --groups all
python extended_experiments.py --synthetic --groups all ofat
# Plot a new extended run:
python plot_experiments.py --output results/extended_rerun
```

## Existing results and FAR

- `original/results/`: preserved original-study CSVs, figures, selected checkpoint, and epoch logs.
- `results/full/`: preserved complete GPU extended-run evidence, including run checkpoints, per-run JSON, CSVs, figures, and original metadata.
- `results/archived_figures/`: preserved original Figure 7.
- `original/historical_source.zip`: provenance only; exact old source matching the GPU metadata and prior original notebook/module snapshots. Neither active notebook imports this archive.
- New runs use Accuracy, Macro Precision, Macro Recall, Macro F1, MCC and False Alarm Rate (FAR). FAR is the fraction of true benign rows predicted as an attack.
- Old CSVs and run metadata retain their actual historical Balanced Accuracy field. Do not rename this to FAR. The new `original/results/test_metrics_comparison_far.csv` derives the final-test FAR from saved benign recalls, without training or inference.
- The previous GPU `results/full/` metadata hashes describe the old pre-FAR source; it is deliberately not a resume directory for the new code. The exact source matching its hashes is included in the historical archive. New training is not required for the existing report.

## Experiments

| Group | Protocol | Main figure |
| :---- | :---- | :---- |
| `extended` | Adam and SGD with two learning rates each, 50 epochs, patience 50, same baseline, seed 42 | `Fig_extended_convergence`, `Fig_majority_collapse` |
| `factorial` | Width {64,128,512} x dropout {0,0.2,0.5}, nine runs, seed 42 | `Fig_width_dropout_interaction` |
| `matched` | (L,H)=(1,472),(2,128),(3,95), approximately 22.7k parameters each, seed 42 | `Fig_parameter_matched_depth` |
| `seeds` | ReLU, Leaky ReLU, tanh, seeds 42/123/2026, fixed split | `Fig_activation_multi_seed` |
| `architecture` | Original selected MLP head, standard MLP, embedding \+ mean pooling (0 attention), 1 and 2 attention blocks, seeds 42/123/2026; all trained fresh | `Fig_architecture_ablation`, `Fig_model_timing_comparison`, `Fig_inference_latency_percentiles` |
| `gradients` | Baseline activation comparison, first 5 training batches per epoch, weight-gradient RMS and first/last ratio, seed 42 | `Fig_gradient_propagation` |
| `ofat` (optional) | Original 16 controlled configurations \+ combined, 15 epochs, patience 3 | New `Fig7_hyperparameter_analysis` from this run |

Default groups exclude `ofat`: its real original results already exist. For new factorial/matched/seed runs we reuse only identical new configurations in the same results directory; all nine factorial cells are measured under the new environment rather than mixing original and new runs. Default architecture comparison always freezes the original selected head (3 x 512, Adam 0.001, ReLU, dropout 0). It is not automatically retuned even if an optional OFAT rerun produces a different best configuration. The embedding-only control is an affine projection to 32 dimensions before the head (mean pooling of per-feature affine embeddings); it is useful for isolating the incremental effect of attention but has a different inductive bias from the raw MLP. No new claim of significance is made from three seeds. Diagnostics are separate runs and not included in timing comparisons.

## Figure 7 already available

`results/archived_figures/Fig7_hyperparameter_analysis.pdf` and `.png` were generated from the supplied original `experiment_results.csv` (17 records, full precision) and 236 original epoch log lines (rounded to four decimal places), extracted from the supplied notebook cells. All 17 restored checkpoints were checked against the CSV within rounding tolerance. The stars identify restored checkpoints. Subplots (c,d) share a y-axis range; (a,b) use their own scales. Use this file in the existing report if keeping the original numerical results. Use the newly generated `results/extended_ofat/figures/Fig7_hyperparameter_analysis.pdf` only if you rerun OFAT and update the corresponding numbers in the text/table. Do not mix original and new numbers silently.

## Timing methodology

All four architectures are evaluated on the same hardware, data, precision, seed list, batch size and stopping rule. Actual total training times can differ because early stopping selects different epochs; report epochs run and per-epoch update time alongside total fit time.

- `fit_seconds`: synchronized wall-clock time from immediately before the first epoch to restored-checkpoint train/validation evaluation, including all training updates, per-epoch evaluation, prediction metrics and checkpoint copying; excludes model creation, loading data, separate inference benchmark and disk export.  
- `update_seconds`: total synchronized wall-clock time of the training batches only (loading, transfer, forward, backward, optimizer and loss accounting); `update_seconds_per_epoch` divides by actual epochs run. Training is FP32, no AMP or compilation introduced.  
- Inference: `model.eval()` \+ `torch.inference_mode()`, inputs already on the device, no scaling, CPU-to-device transfer, argmax, or file I/O. Fixed validation samples (not test); 20 warm-up forwards before each batch size, then 200 repeats for batch 1 and 60 for batch 1024; `perf_counter` and CUDA synchronization around each forward. Record per-call samples, mean, median/p50, p95, and throughput \= batch size / mean latency. This is model-only forward latency, not end-to-end network IDS latency or streaming throughput. The batch-1024 time includes synchronization per batch. Actual batch size is recorded (quick/synthetic may be smaller).  
- Timing figures use means of per-seed summaries with sample standard deviation error bars. Run architecture group in one uninterrupted session on the same GPU when reporting absolute time. Metadata prevents mixing different device types, software versions, source hashes and data. A resume on another GPU of the same model can still have different contention/clocks; use a fresh output directory for a strict timing comparison. The first training epoch may include lazy initialization, and measurements depend on runtime load. No speed results from the old hardware are mixed into the new figure.

## Saved outputs

A completed extended run directory (e.g. `results/extended_rerun/`) contains `metadata.json`, `members.json`, `runs/*.json`, `runs/*.pt` (restored CPU checkpoint), `summary.csv`, `epoch_history.csv`, `prediction_counts.csv`, `gradient_history.csv`, `inference_timing.csv`, `inference_raw.csv`, aggregate CSVs and vector PDF/PNG figures. Completed JSON files are the completion marker; interrupted runs restart, not individual epochs. Same configuration, seed, budget and instrumentation are reused across groups. Checkpoint files can be large. Keep the Drive folder intact for resuming. `original/results` contains old results, not new experiments. Original test scores were already inspected in the earlier report; new experiments are validation-only and never read test metrics or choose models on them. A fresh capture-disjoint evaluation would be needed to make stronger generalization claims.

## Validation of this repackaging

The supplied source was inspected and the duplicated notebook implementations removed. Historical result files, checkpoints and data are preserved unchanged. The two notebook setup cells locate and verify the same root module. See `VALIDATION.md` for the checks performed on this package. The original full GPU runs were not repeated.
