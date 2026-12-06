# Flavivirus Classification Benchmark

Code and experimental resources for the paper:

**Fast and alignment-free flavivirus classification from low-coverage genomes**

## Overview

DiCNN-UniK is a dual-input convolutional neural network that combines unique k-mer
representations for alignment-free classification of flavivirus genomes. This
repository provides the implementation and the full experimental setup used to
evaluate the model under varying levels of genomic coverage.

All models are trained and evaluated on identical data partitions using a common
evaluation protocol. Stochastic models are trained across five random seeds.

## Models

| Model | Description |
|---|---|
| **DiCNN-UniK** | Dual-input CNN with k = 5 and k = 6 branches |
| **CNN-UniK k=5 / k=6** | Single-input ablations |
| **ntCNN** | Nucleotide-level CNN without k-mer encoding |
| **Classical ML** | Logistic Regression, Random Forest and XGBoost on k-mer counts |
| **HyenaDNA-TM** | Fine-tuned HyenaDNA genomic foundation model |

## Evaluation

- Internal held-out evaluation
- External validation on low-coverage genomes (three coverage ranges)
- Multi-seed training (five seeds) for stochastic models
- Runtime and computational cost comparison

## Relationship to the original DiCNN-UniK

The DiCNN-UniK architecture, original data and training scripts are available at
https://github.com/AfsheenShahid/DiCNN-UniK. This repository extends that work
with updated datasets, standardized data partitions, additional baseline models,
multi-seed experiments and external validation.

## Repository structure

*To be added.*

## Citation

If you use this code, please cite:

[Citation will be added upon publication.]

## License

This project is licensed under the GPL-3.0 License, consistent with the original
DiCNN-UniK repository.
