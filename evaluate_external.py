"""
evaluate_external.py

Evaluates the trained DiCNN-UniK models and their single-input ablations
on the external validation sets. Each external file is used in full.

For every training seed, the script loads that seed's model and
tokenizers, takes the padding length from the model's input shape, and
reports per-seed metrics, mean +/- SD and the ensemble (mean predicted
probability across seeds). k-mers containing ambiguous bases that are
not in the tokenizer vocabulary are dropped during encoding.

Usage:
    python evaluate_external.py \
        --model_name DiCNN \
        --files flavi_raw_test_70_90_dedup.csv \
                flavi_raw_test_50_70_dedup.csv \
                flavi_raw_test_20_50_dedup.csv \
        --out results_dual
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
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json


def generate_kmers(sequence, k):
    """Generate overlapping k-mers from a nucleotide sequence."""
    if len(sequence) < k:
        return []
    return [sequence[i:i + k] for i in range(len(sequence) - k + 1)]


def model_input_lengths(model):
    """Padding length per input, read from the model itself.

    Returns {'input_k5': 11239, 'input_k6': 11238} or similar, so no
    constant has to be kept in sync with the training data.
    """
    lengths = {}
    for tensor in model.inputs:
        name = tensor.name.split(':')[0].split('/')[0]
        lengths[name] = int(tensor.shape[1])
    return lengths


def encode(sequences, tokenizer, k, max_len):
    kmers = [generate_kmers(s, k) for s in sequences]
    encoded = tokenizer.texts_to_sequences(kmers)
    return pad_sequences(encoded, maxlen=max_len, padding='post')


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


def predict_one_seed(run_dir, model_file, df, k_sizes, class_names):
    """Load one seed's model and tokenizers, return its probabilities."""
    model = load_model(os.path.join(run_dir, model_file))
    lengths = model_input_lengths(model)

    inputs = {}
    for k in k_sizes:
        with open(os.path.join(run_dir, f'tokenizer_k{k}.json'),
                  encoding='utf-8') as f:
            tokenizer = tokenizer_from_json(json.load(f))
        key = f'input_k{k}'
        max_len = lengths.get(key, list(lengths.values())[k_sizes.index(k)])
        inputs[key] = encode(df['Sequence'].astype(str), tokenizer, k, max_len)

    return model.predict(inputs, verbose=0)


def main(model_name, files, k_sizes, out_dir):

    run_dirs = sorted(glob.glob(f'{model_name}_seed*_artifacts'),
                      key=lambda s: int(re.search(r'seed(\d+)', s).group(1)))
    if not run_dirs:
        print(f"No directories matching '{model_name}_seed*_artifacts' were found.")
        return

    print(f"Found {len(run_dirs)} run directories")

    # Keep only the runs that actually hold a model file; a directory
    # without one is reported and skipped rather than aborting.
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

        probs = []
        for d in run_dirs:
            probs.append(predict_one_seed(d, weights[d], df, k_sizes, class_names))
        P = np.stack(probs)

        per_seed = pd.DataFrame([compute_metrics(y_true, P[i])
                                 for i in range(len(run_dirs))])
        per_seed.insert(0, 'seed', seeds)
        print(per_seed.round(4).to_string(index=False))

        print("\n  mean +/- sd across seeds")
        row = {'set': tag, 'n': len(df)}
        for col in ('accuracy', 'macro_F1', 'MCC', 'AUC_macro'):
            m, s = per_seed[col].mean(), per_seed[col].std()
            print(f"    {col:<10} {m:.4f} +/- {s:.4f}")
            row[col] = f"{m:.4f} +/- {s:.4f}"

        mean_probs = P.mean(0)
        ens = compute_metrics(y_true, mean_probs)
        print("\n  ensemble")
        for col, val in ens.items():
            print(f"    {col:<10} {val:.4f}")
            row[f'ens_{col}'] = round(val, 4)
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
        description="Evaluate trained models on external validation sets.")
    parser.add_argument('--model_name', type=str, default='DiCNN_Kmer_Classifier',
                        help='Model name prefix used during training.')
    parser.add_argument('--files', type=str, nargs='+', required=True,
                        help='External validation CSV files.')
    parser.add_argument('--k_sizes', type=int, nargs='+', default=[5, 6],
                        help='Must match training.')
    parser.add_argument('--out', type=str, default='results_external')
    args = parser.parse_args()
    main(args.model_name, args.files, args.k_sizes, args.out)
