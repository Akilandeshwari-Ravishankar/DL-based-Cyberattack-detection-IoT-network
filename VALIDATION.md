# Validation of unified project

- PASS: Byte-for-byte verification: 128 supplied data/result files, including checkpoints, figures, metadata and original CSVs; active FAR source also unchanged.
- PASS: All four Python scripts and all code cells in both notebooks compile; one active iot_ids.py and two notebooks; no duplicate model/training/metric definitions in the main notebook; no active balanced_accuracy references.
- PASS: Executed exact FAR/metric function with NumPy/scikit-learn: six metric keys, 2/4 benign misclassifications -> FAR 0.5, no-benign split -> NaN.
- PASS: Verified archived pre-FAR source hashes match results/full/metadata.json and original dataset SHA-256.
- PASS: Derived old test FAR table verified against false-alarm counts 751/3530 (MLP) and 562/3530 (attention).
- PASS: Executed local main setup in a throwaway folder: shared root and distinct timestamped results path successfully selected.
- PASS: Replotted all 9 extended PDF/PNG figure pairs and archival Figure 7 from existing CSVs in a throwaway directory; archive inputs and outputs in delivered folder were not modified.
- PASS: Verified all 40 extended group entries (38 distinct runs) have both JSON log and checkpoint files.

## Limitations

PyTorch and pyarrow are not installed in the packaging runtime. The full notebook training/inference pipelines and GPU timing were not executed here. The exact metric function and plotting were executed independently as described above; the complete saved results were checked byte-for-byte. Run either notebook with QUICK_CHECK=True on Colab for an end-to-end smoke check before starting a full rerun.
