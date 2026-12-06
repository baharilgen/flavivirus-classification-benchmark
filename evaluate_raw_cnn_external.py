"""
evaluate_raw_cnn_external.py

Evaluates the trained ntCNN models on the external validation sets.
Each external file is used in full.

The script follows evaluate_external.py, except that sequences are
encoded at the nucleotide level, as in training, instead of with a
k-mer tokenizer. For every training seed, it loads that seed's model,
takes the padding length from the model's input shape, and reports
per-seed metrics, mean +/- SD and the ensemble (mean predicted
probability across seeds).

Usage:
    python evaluate_raw_cnn_external.py \
        --model_name RawCNN --representation embedding \
        --files flavi_raw_test_70_90_dedup.csv \
                flavi_raw_test_50_70_dedup.csv \
                flavi_raw_test_20_50_dedup.csv \
        --out results_rawcnn
"""

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, f1_score, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score)
from tensorflow.keras.models import load_model

# Must match raw_cnn_ablation.py exactly.
NUCLEOTIDES = ['A', 'C', 'G', 'T']
NUM_CHANNELS = len(NUCLEOTIDES) + 1
BASE_TO_INT = {b: i + 1 for i, b in enumerate(NUCLEOTIDES)}
EMBED_VOCAB_SIZE = len(NUCLEOTIDES) + 2


def one_hot_encode_sequence(sequence, max_len):
    encoding = np.zeros((max_len, NUM_CHANNELS), dtype=np.float32)
    seq = sequence.upper()[:max_len]
    for i, base in enumerate(seq):
        if base in NUCLEOTIDES:
            encoding[i, NUCLEOTIDES.index(base)] = 1.0
        else:
            encoding[i, NUM_CHANNELS - 1] = 1.0
    return encoding


def integer_encode_sequence(sequence, max_len):
    encoding = np.zeros((max_len,), dtype=np.int32)
    seq = sequence.upper()[:max_len]
    for i, base in enumerate(seq):
        encoding[i] = BASE_TO_INT.get(base, EMBED_VOCAB_SIZE - 1)
    return encoding


def encode(sequences, representation, max_len):
    if representation == 'onehot':
        return np.stack([one_hot_encode_sequence(s, max_len) for s in sequences])
    return np.stack([integer_encode_sequence(s, max_len) for s in sequences])


def model_input_length(model):
    """Padding length, read from the model itself, so no constant has to
    be kept in sync with the training data."""
    return int(model.inputs[0].shape[1])


def compute_metrics(y_true, probs):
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
        # a class may be absent from an external set
        out['AUC_macro'] = np.nan
    return out


def main(model_name, representation, files, out_dir):

    run_dirs = sorted(glob.glob(f'{model_name}_seed*_artifacts'),
                      key=lambda s: int(re.search(r'seed(\d+)', s).group(1)))
    if not run_dirs:
        print(f"No directories matching '{model_name}_seed*_artifacts' were found.")
        return

    print(f"Found {len(run_dirs)} run directories")

    # Keep only runs that hold a model file; report and skip the others
    # rather than aborting the whole evaluation.
    weights, kept = {}, []
    for d in run_dirs:
        found = [f for f in os.listdir(d) if f.endswith(('.h5', '.keras'))]
        if found:
            weights[d] = found[0]
            kept.append(d)
        else:
            print(f"  no model file in {os.path.basename(d)}, skipping")

    if not kept:
        print("No model files found in any run directory.")
        return

    run_dirs = kept
    seeds = [int(re.search(r'seed(\d+)', d).group(1)) for d in run_dirs]
    print(f"Evaluating seeds {seeds}")

    with open(os.path.join(run_dirs[0], 'label_classes.json')) as f:
        class_names = json.load(f)
    class_index = {name: i for i, name in enumerate(class_names)}
    print(f"{len(class_names)} classes\n")

    # Load every model once, up front: the encoding depends only on the
    # padding length, which is identical across seeds, so each external
    # file is encoded once and reused for all seeds.
    models = [load_model(os.path.join(d, weights[d])) for d in run_dirs]
    max_len = model_input_length(models[0])
    print(f"Input length read from model: {max_len}\n")

    os.makedirs(out_dir, exist_ok=True)
    summary_rows = []

    for path in files:
        if not os.path.exists(path):
            print(f"--- {path}: file not found, skipping ---\n")
            continue

        df = pd.read_csv(path)
        tag = os.path.splitext(os.path.basename(path))[0]
        print(f"{'=' * 62}\n{tag}: {len(df)} sequences\n{'=' * 62}")

        unknown = set(df['Organism_Name']) - set(class_index)
        if unknown:
            print(f"  labels not seen in training, dropped: {sorted(unknown)}")
            df = df[df['Organism_Name'].isin(class_index)].reset_index(drop=True)

        y_true = df['Organism_Name'].map(class_index).to_numpy()
        X = encode(df['Sequence'].astype(str), representation, max_len)

        P = np.stack([m.predict(X, verbose=0) for m in models])

        per_seed = pd.DataFrame([compute_metrics(y_true, P[i])
                                 for i in range(len(models))])
        per_seed.insert(0, 'seed', seeds)
        print(per_seed.round(4).to_string(index=False))

        print("\n  mean +/- sd across seeds")
        row = {'set': tag, 'n': len(df)}
        for col in ('accuracy', 'macro_F1', 'MCC', 'AUC_macro'):
            m, s = per_seed[col].mean(), per_seed[col].std()
            print(f"    {col:<10} {m:.4f} +/- {s:.4f}")
            row[col] = f"{m:.4f} +/- {s:.4f}"

        mean_probs = P.mean(0)
        print("\n  ensemble")
        for col, val in compute_metrics(y_true, mean_probs).items():
            print(f"    {col:<10} {val:.4f}")
            row[f'ens_{col}'] = round(float(val), 4)
        summary_rows.append(row)

        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, mean_probs.argmax(1),
            labels=np.arange(len(class_names)), zero_division=0)
        per_class = pd.DataFrame({'Class': class_names, 'Precision': precision,
                                  'Recall': recall, 'F1-Score': f1,
                                  'Support': support})
        print("\n  per-class (ensemble)")
        print(per_class[per_class['Support'] > 0].round(4).to_string(index=False))

        per_seed.to_csv(os.path.join(out_dir, f'{tag}_per_seed.csv'), index=False)
        per_class.to_csv(os.path.join(out_dir, f'{tag}_per_class.csv'), index=False)
        pd.DataFrame(confusion_matrix(y_true, mean_probs.argmax(1),
                                      labels=np.arange(len(class_names))),
                     index=class_names, columns=class_names).to_csv(
            os.path.join(out_dir, f'{tag}_confusion_matrix.csv'))
        np.save(os.path.join(out_dir, f'{tag}_probs.npy'), P)
        print()

    if summary_rows:
        summary = pd.DataFrame(summary_rows)
        summary.to_csv(os.path.join(out_dir, 'external_summary.csv'), index=False)
        print(f"{'=' * 62}\nSummary\n{'=' * 62}")
        print(summary.to_string(index=False))
        print(f"\nSaved to {out_dir}/")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Evaluate the raw CNN ablation on external validation sets.")
    parser.add_argument('--model_name', type=str, default='RawCNN',
                        help="Prefix used for the per-seed artifact directories.")
    parser.add_argument('--representation', type=str,
                        choices=['onehot', 'embedding'], default='embedding',
                        help='Must match the representation used in training.')
    parser.add_argument('--files', type=str, nargs='+', required=True,
                        help='External validation CSV files.')
    parser.add_argument('--out', type=str, default='results_rawcnn')
    args = parser.parse_args()
    main(args.model_name, args.representation, args.files, args.out)
