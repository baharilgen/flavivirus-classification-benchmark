# Flavivirus Classification Benchmark

This repository contains the code and experimental resources for a comparative benchmark of alignment-free flavivirus classification methods under varying levels of genomic coverage.

## Overview

The study systematically evaluates deep learning and conventional machine learning approaches using consistent data partitions and evaluation protocols.

The benchmark includes:

- **DiCNN-UniK:** Original dual-branch architecture and single-branch ablations.
- **Raw CNN:** Nucleotide-level convolutional neural network.
- **Classical machine learning:** Logistic Regression, Random Forest, and XGBoost using k-mer count representations.
- **HyenaDNA:** Fine-tuned pretrained genomic foundation model.

Experiments include internal held-out evaluation, external validation under reduced genomic coverage, and repeated training across five random seeds for stochastic models.

## Relationship to the Original DiCNN-UniK

This benchmark builds upon the original DiCNN-UniK architecture and training implementation developed in the earlier study.

The present work extends the experimental evaluation through additional baseline models, updated datasets, standardized data partitions, multi-seed experiments, and comparative analysis.

The original implementation and publication will be linked and cited here.

## Repository Structure

Code, experimental configurations, dataset documentation, and results will be organized and added as the repository is prepared for public release.

## Availability

The repository is currently under preparation. Code and documentation will be made available following verification of reproducibility and applicable licensing and data-sharing requirements.
