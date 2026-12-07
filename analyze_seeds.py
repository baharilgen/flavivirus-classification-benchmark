"""
analyze_seeds.py
=====================================================================
Aggregate internal test results across multiple training seeds.

Reads the per-seed artefacts written by train_and_evaluate.py:
    <model>_seed<N>_artifacts/test_probs.npy
    <model>_seed<N>_artifacts/test_labels.npy
    <model>_seed<N>_artifacts/label_classes.json

The model is never reloaded and the train/test split is never
reconstructed, so this runs in seconds.

Outputs:
    - per-seed accuracy / macro-F1 / MCC / AUC, plus mean +/- sd
    - ensemble metrics (mean predicted probability across seeds)
    - per-class precision / recall / F1
    - confusion matrix (csv, pdf, png)
    - ROC curves (pdf, png)

Usage:
    python analyze_seeds.py
    python analyze_seeds.py --model_name DiCNN_k5
=====================================================================
"""

import argparse
import glob
import json
import os
import re
from itertools import cycle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, auc, confusion_matrix,
                             f1_score, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score,
                             roc_curve)
from sklearn.preprocessing import label_binarize


def compute_metrics(y_true, probs):
    """Accuracy, macro-F1, MCC and macro AUC for one probability matrix."""
    y_pred = probs.argmax(1)
    out = {
        'accuracy': (y_pred == y_true).mean(),
        'macro_F1': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'MCC': matthews_corrcoef(y_true, y_pred),
    }
    try:
        out['AUC_macro'] = roc_auc_score(y_true, probs, multi_class='ovr',
                                         average='macro')
    except ValueError:
        out['AUC_macro'] = np.nan
    return out


def plot_roc(y_true, probs, class_names, out_path):
    """Per-class, micro- and macro-average ROC curves."""
    y_bin = label_binarize(y_true, classes=np.arange(len(class_names)))
    n_classes = y_bin.shape[1]
    fpr, tpr, roc_auc = {}, {}, {}

    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    fpr['micro'], tpr['micro'], _ = roc_curve(y_bin.ravel(), probs.ravel())
    roc_auc['micro'] = auc(fpr['micro'], tpr['micro'])

    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_classes
    fpr['macro'], tpr['macro'] = all_fpr, mean_tpr
    roc_auc['macro'] = auc(fpr['macro'], tpr['macro'])

    plt.figure(figsize=(12, 10))
    colors = cycle(plt.cm.tab10.colors)
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                 label=f'{class_names[i]} (AUC = {roc_auc[i]:.2f})')
    plt.plot(fpr['micro'], tpr['micro'], color='deeppink', linestyle=':',
             linewidth=3,
             label=f"Micro-average ROC (AUC = {roc_auc['micro']:.2f})")
    plt.plot(fpr['macro'], tpr['macro'], color='navy', linestyle='--',
             linewidth=3,
             label=f"Macro-average ROC (AUC = {roc_auc['macro']:.2f})")
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Chance')
    plt.xlim([-0.01, 1.0])
    plt.ylim([0.0, 1.01])
    plt.xlabel('False Positive Rate', fontsize=16)
    plt.ylabel('True Positive Rate', fontsize=16)
    plt.title('Multi-Class AUC-ROC Curve (ensemble of seeds)', fontsize=18)
    plt.legend(loc='lower right', fontsize=10)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.tight_layout()
    plt.savefig(f'{out_path}.pdf', bbox_inches='tight')
    plt.savefig(f'{out_path}.png', dpi=300, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names, out_path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(12, 10))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names).plot(
        cmap=plt.cm.Blues, ax=ax, values_format='d', xticks_rotation='vertical')
    ax.set_title('DiCNN-UniK Test Set Confusion Matrix (ensemble of seeds)',
                 fontsize=16)
    plt.xlabel('Predicted Class', fontsize=14)
    plt.ylabel('True Class', fontsize=14)
    plt.tight_layout()
    plt.savefig(f'{out_path}.pdf', bbox_inches='tight')
    plt.savefig(f'{out_path}.png', dpi=300, bbox_inches='tight')
    plt.close()


def main(model_name, out_dir):

    run_dirs = sorted(glob.glob(f'{model_name}_seed*_artifacts'),
                      key=lambda s: int(re.search(r'seed(\d+)', s).group(1)))
    if not run_dirs:
        print(f"No directories matching '{model_name}_seed*_artifacts' were found.")
        return

    print(f"Found {len(run_dirs)} runs: {[os.path.basename(d) for d in run_dirs]}\n")

    prob_list, seeds = [], []
    y_true = class_names = None

    for d in run_dirs:
        probs = np.load(os.path.join(d, 'test_probs.npy'))
        labels = np.load(os.path.join(d, 'test_labels.npy'))

        if y_true is None:
            y_true = labels
            with open(os.path.join(d, 'label_classes.json')) as f:
                class_names = json.load(f)
        elif not np.array_equal(y_true, labels):
            # All runs must share the same split; otherwise averaging is invalid.
            print(f"WARNING: {d} used a different test set, skipping.")
            continue

        prob_list.append(probs)
        seeds.append(int(re.search(r'seed(\d+)', d).group(1)))

    P = np.stack(prob_list)                      # (n_seeds, n_samples, n_classes)
    n_seeds, n_samples, n_classes = P.shape
    print(f"{n_seeds} seeds | {n_samples} test sequences | {n_classes} classes\n")

    # ------------------------------------------------------ per-seed metrics
    per_seed = pd.DataFrame([compute_metrics(y_true, P[i]) for i in range(n_seeds)])
    per_seed.insert(0, 'seed', seeds)
    print("=== Per-seed internal test metrics ===")
    print(per_seed.round(4).to_string(index=False))

    print("\n=== Mean +/- sd across seeds ===")
    for col in ('accuracy', 'macro_F1', 'MCC', 'AUC_macro'):
        print(f"  {col:<10} {per_seed[col].mean():.4f} +/- {per_seed[col].std():.4f}")

    # ------------------------------------------------------ ensemble
    mean_probs = P.mean(0)
    print("\n=== Ensemble (mean predicted probability across seeds) ===")
    for col, val in compute_metrics(y_true, mean_probs).items():
        print(f"  {col:<10} {val:.4f}")

    # ------------------------------------------------------ per class
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, mean_probs.argmax(1), labels=np.arange(n_classes), zero_division=0)
    per_class = pd.DataFrame({'Class': class_names, 'Precision': precision,
                              'Recall': recall, 'F1-Score': f1,
                              'Support': support})
    print("\n=== Per-class metrics (ensemble) ===")
    print(per_class.round(4).to_string(index=False))

    # ------------------------------------------------------ save
    os.makedirs(out_dir, exist_ok=True)
    per_seed.to_csv(os.path.join(out_dir, f'{model_name}_per_seed.csv'), index=False)
    per_class.to_csv(os.path.join(out_dir, f'{model_name}_per_class.csv'), index=False)
    pd.DataFrame(confusion_matrix(y_true, mean_probs.argmax(1)),
                 index=class_names, columns=class_names).to_csv(
        os.path.join(out_dir, f'{model_name}_confusion_matrix.csv'))

    plot_confusion_matrix(y_true, mean_probs.argmax(1), class_names,
                          os.path.join(out_dir, f'{model_name}_testcm'))
    plot_roc(y_true, mean_probs, class_names,
             os.path.join(out_dir, f'{model_name}_roc'))

    print(f"\nSaved to {out_dir}/")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Aggregate internal test results across training seeds.")
    parser.add_argument('--model_name', type=str, default='DiCNN_Kmer_Classifier',
                        help='Model name prefix used during training.')
    parser.add_argument('--out', type=str, default='results',
                        help='Directory for tables and figures.')
    args = parser.parse_args()
    main(args.model_name, args.out)
