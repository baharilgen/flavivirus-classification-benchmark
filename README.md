# Flavivirus Classification Benchmark

Code and experimental resources for the paper:

**Fast and alignment-free flavivirus classification from low-coverage genomes**

## Overview

DiCNN-UniK is a dual-input convolutional neural network built on universal k-mer
libraries for alignment-free classification of flavivirus genomes. This repository
provides the implementation and the full experimental setup used to evaluate the
model under varying levels of genomic coverage.

All models are trained and evaluated on identical data partitions using a common
evaluation protocol. Stochastic models are trained across five random seeds.

## Models

| Model | Description |
|---|---|
| **DiCNN-UniK** | Dual-input CNN with k = 5 and k = 6 branches |
| **CNN-UniK k=5 / k=6** | Single-input ablations |
| **ntCNN** | Nucleotide-level CNN without k-mer encoding |
| **Classical ML** | Logistic Regression, Random Forest and XGBoost on k-mer frequencies |
| **HyenaDNA-TM** | Fine-tuned HyenaDNA genomic foundation model |

## Evaluation

- Internal held-out evaluation
- External validation on low-coverage genomes (three coverage ranges)
- Multi-seed training (five seeds) for stochastic models
- Runtime and computational cost comparison

## Relationship to the original DiCNN-UniK

The original DiCNN-UniK architecture and training scripts are available at
https://github.com/AfsheenShahid/DiCNN-UniK.

This repository provides the re-curated datasets and updated data partitions used
in this study, together with additional baseline models, multi-seed experiments and
external validation under reduced genomic coverage.

## Repository structure

| File | Purpose |
|---|---|
| `model_architecture.py` | DiCNN-UniK architecture (from the original repository) |
| `train_and_evaluate.py` | Training with stratified split (seed 5691) and per-seed evaluation |
| `analyze_seeds.py` | Aggregates results across seeds (mean ± SD and ensemble) |
| `evaluate_external.py` | External validation of DiCNN-UniK and its ablations |
| `raw_cnn_ablation.py` | ntCNN training |
| `evaluate_raw_cnn_external.py` | External validation of ntCNN |
| `ml_baseline_seeds.py` | Classical ML baselines (LR, RF, XGBoost) |
| `Flavi_training_data_dedup.zip` | Curated dataset (6,302 training / 1,576 held-out after split) |
| `flavi_raw_test_70_90_dedup.csv` | External test set, 70–90% genomic coverage |
| `flavi_raw_test_50_70_dedup.csv` | External test set, 50–70% genomic coverage |
| `flavi_raw_test_20_50_dedup.csv` | External test set, 20–50% genomic coverage |
| `hyenadna_tm.py` | HyenaDNA-TM fine-tuning (masked max pooling) and evaluation |
| `plot_ensemble.py` | Confusion matrices and ROC curves of the HyenaDNA-TM five-seed ensemble |
| `models/` | Pre-trained DiCNN-UniK weights and tokenizers for seeds 0–4 |

## How to reproduce

Unzip `Flavi_training_data_dedup.zip` first; it contains `Flavi_training_data_dedup.csv`.

All runs use the same stratified split (seed 5691). Stochastic models are trained
with seeds 0–4.

### Pre-trained weights

Pre-trained DiCNN-UniK weights for all five seeds are provided in the `models/` folder. Keep the folder and file names unchanged, since `evaluate_external.py` loads them from this structure. To reproduce the external validation without retraining, copy the five `DiCNN_dual_seed*_artifacts` folders next to the test CSV files and run:

```bash
python evaluate_external.py --model_name DiCNN_dual --k_sizes 5 6 \
  --files flavi_raw_test_70_90_dedup.csv flavi_raw_test_50_70_dedup.csv flavi_raw_test_20_50_dedup.csv \
  --out results_external
```

### DiCNN-UniK (dual input, k = 5 and k = 6)

```bash
for s in 0 1 2 3 4; do
  python train_and_evaluate.py --data_path Flavi_training_data_dedup.csv \
    --k_sizes 5 6 --model_name DiCNN --seed $s
done
python analyze_seeds.py --model_name DiCNN
python evaluate_external.py --model_name DiCNN --k_sizes 5 6 \
  --files flavi_raw_test_70_90_dedup.csv flavi_raw_test_50_70_dedup.csv flavi_raw_test_20_50_dedup.csv \
  --out results_dual
```

### CNN-UniK k=5 (single-input ablation)

```bash
for s in 0 1 2 3 4; do
  python train_and_evaluate.py --data_path Flavi_training_data_dedup.csv \
    --k_sizes 5 --model_name DiCNN_k5 --seed $s
done
python analyze_seeds.py --model_name DiCNN_k5
python evaluate_external.py --model_name DiCNN_k5 --k_sizes 5 \
  --files flavi_raw_test_70_90_dedup.csv flavi_raw_test_50_70_dedup.csv flavi_raw_test_20_50_dedup.csv \
  --out results_k5
```

### CNN-UniK k=6 (single-input ablation)

```bash
for s in 0 1 2 3 4; do
  python train_and_evaluate.py --data_path Flavi_training_data_dedup.csv \
    --k_sizes 6 --model_name DiCNN_k6 --seed $s
done
python analyze_seeds.py --model_name DiCNN_k6
python evaluate_external.py --model_name DiCNN_k6 --k_sizes 6 \
  --files flavi_raw_test_70_90_dedup.csv flavi_raw_test_50_70_dedup.csv flavi_raw_test_20_50_dedup.csv \
  --out results_k6
```

### ntCNN (nucleotide-level CNN)

```bash
for s in 0 1 2 3 4; do
  python raw_cnn_ablation.py --data_path Flavi_training_data_dedup.csv \
    --representation embedding --output_dir RawCNN --seed $s
done
python evaluate_raw_cnn_external.py --model_name RawCNN --representation embedding \
  --files flavi_raw_test_70_90_dedup.csv flavi_raw_test_50_70_dedup.csv flavi_raw_test_20_50_dedup.csv \
  --out results_rawcnn
```

### Classical ML baselines

```bash
python ml_baseline_seeds.py \
  --train_path Flavi_training_data_dedup.csv \
  --external flavi_raw_test_70_90_dedup.csv flavi_raw_test_50_70_dedup.csv flavi_raw_test_20_50_dedup.csv \
  --seeds 0 1 2 3 4 \
  --out results_ml
```

### HyenaDNA-TM 

```bash
pip install "transformers==4.57.6"
for s in 0 1 2 3 4; do
  python hyenadna_tm.py --data_path Flavi_training_data_dedup.csv --seed $s \
    --external flavi_raw_test_70_90_dedup.csv flavi_raw_test_50_70_dedup.csv flavi_raw_test_20_50_dedup.csv \
    --out results_hyenadna
done
```

## Citation

If you use this code, please cite the preprint:

Shahid A, İlgen B, Ulrich J-U, Kühnert D. Fast and alignment-free flavivirus classification from low-coverage genomes. bioRxiv, 2026. [doi:10.64898/2026.02.20.706982](https://doi.org/10.64898/2026.02.20.706982)

```bibtex
@article{Shahid2026flavivirus,
  author    = {Shahid, Afsheen and {\.I}lgen, Bahar and Ulrich, Jens-Uwe and K{\"u}hnert, Denise},
  title     = {Fast and alignment-free flavivirus classification from low-coverage genomes},
  journal   = {bioRxiv},
  year      = {2026},
  doi       = {10.64898/2026.02.20.706982},
  note      = {Preprint, version 2},
  publisher = {Cold Spring Harbor Laboratory}
}
```

## License

This project is licensed under the GPL-3.0 License, consistent with the original
DiCNN-UniK repository.
