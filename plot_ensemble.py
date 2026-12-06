"""
plot_ensemble.py

Confusion matrix and ROC curves for the five-seed ensemble of a model on one
test set (Supplementary Figures S2-S4). The ensemble prediction is the mean
predicted probability across seeds.

Works with the probabilities saved by hyenadna_tm.py (one file per seed) and by
evaluate_external.py (one file with all seeds stacked).

Usage:
    python plot_ensemble.py \
        --probs "results_hyenadna/seed*/flavi_raw_test_70_90_dedup_probs.npy" \
        --classes results_hyenadna/seed0/label_classes.json \
        --test_csv flavi_raw_test_70_90_dedup.csv \
        --name hyenadna_70_90 --out figures
"""

import argparse
import glob
import json
import os
from itertools import cycle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.preprocessing import label_binarize


def load_probs(patterns):
    files = sorted(f for p in patterns for f in glob.glob(p))
    if not files:
        raise FileNotFoundError(f"No probability files match {patterns}")
    arrays = [np.load(f) for f in files]
    if len(arrays) == 1 and arrays[0].ndim == 3:
        return arrays[0]                      # (seeds, n, classes)
    return np.stack(arrays)                   # one (n, classes) file per seed


def main(prob_patterns, classes_path, test_csv, name, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(classes_path) as f:
        class_names = json.load(f)
    class_index = {c: i for i, c in enumerate(class_names)}

    df = pd.read_csv(test_csv)
    df = df[df['Organism_Name'].isin(class_index)].reset_index(drop=True)
    y_true = df['Organism_Name'].map(class_index).to_numpy()

    P = load_probs(prob_patterns)
    if P.shape[1] != len(y_true):
        raise ValueError(f"{P.shape[1]} predictions but {len(y_true)} labels")
    probs = P.mean(0)
    y_pred = probs.argmax(1)
    print(f"{name}: {P.shape[0]} seeds, {len(y_true)} sequences")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                annot_kws={"size": 13})
    plt.ylabel('True Class', fontsize=14)
    plt.xlabel('Predicted Class', fontsize=14)
    plt.xticks(fontsize=12, rotation=90)
    plt.yticks(fontsize=12)
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        plt.savefig(os.path.join(out_dir, f'{name}_confusion_matrix.{ext}'),
                    dpi=300, bbox_inches='tight')
    plt.close()

    # ROC curves (classes present in the test set) and macro average
    y_bin = label_binarize(y_true, classes=np.arange(len(class_names)))
    valid = [i for i in range(len(class_names)) if y_bin[:, i].sum() > 0]
    fpr, tpr, roc_auc = {}, {}, {}
    for i in valid:
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    all_fpr = np.unique(np.concatenate([fpr[i] for i in valid]))
    mean_tpr = np.mean([np.interp(all_fpr, fpr[i], tpr[i]) for i in valid], axis=0)
    auc_macro = auc(all_fpr, mean_tpr)

    plt.figure(figsize=(10, 8))
    for i, c in zip(valid, cycle(plt.cm.tab10.colors)):
        plt.plot(fpr[i], tpr[i], color=c, lw=2,
                 label=f'{class_names[i]} (AUC = {roc_auc[i]:.2f})')
    plt.plot(all_fpr, mean_tpr, 'navy', ls='--', lw=3,
             label=f'Macro-average (AUC = {auc_macro:.2f})')
    plt.plot([0, 1], [0, 1], 'k--', lw=1.5)
    plt.xlabel('False Positive Rate', fontsize=14)
    plt.ylabel('True Positive Rate', fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        plt.savefig(os.path.join(out_dir, f'{name}_roc_curve.{ext}'),
                    dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Macro-AUC: {auc_macro:.4f} | saved to {out_dir}/")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Confusion matrix and ROC curves for a five-seed ensemble.")
    parser.add_argument('--probs', nargs='+', required=True,
                        help='Probability file(s) (.npy), one per seed or one stacked file.')
    parser.add_argument('--classes', required=True, help='label_classes.json')
    parser.add_argument('--test_csv', required=True, help='Test set CSV file.')
    parser.add_argument