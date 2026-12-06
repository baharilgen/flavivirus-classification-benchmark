"""
ml_baseline_seeds.py

Classical ML baselines (logistic regression, random forest and XGBoost)
evaluated under the same protocol as train_and_evaluate.py.

Features are normalised k-mer frequencies (k = 5 and k = 6, ambiguous
k-mers excluded). The baselines use the same stratified 80/20 split
(RANDOM_STATE = 5691) as the neural models, are trained with several
seeds (reported as mean +/- SD and as an ensemble), and are evaluated
on the internal held-out set and all external test sets in one run,
with predicted probabilities saved per seed.

Logistic regression and XGBoost are deterministic in this configuration,
so their results do not vary across seeds; only random forest does.
Features are computed once and reused across seeds.

Usage:
    python ml_baseline_seeds.py \
        --train_path Flavi_training_data_dedup.csv \
        --external flavi_raw_test_70_90_dedup.csv \
                   flavi_raw_test_50_70_dedup.csv \
                   flavi_raw_test_20_50_dedup.csv \
        --seeds 0 1 2 3 4 \
        --out results_ml
"""

import os
import json
import argparse
import itertools
from collections import Counter

import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_recall_fscore_support,
    confusion_matrix,
    matthews_corrcoef,
    f1_score,
    roc_auc_score,
)

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


RANDOM_STATE = 5691          # split seed (fixed, same train/test for all runs)
TEST_SIZE = 0.2
K_SIZES = [5, 6]


# ----------------------------------------------------------------------
# 1. k-mer frequency features
# ----------------------------------------------------------------------
def generate_all_kmers(k):
    return [''.join(p) for p in itertools.product('ACGT', repeat=k)]


def kmer_frequency_vector(sequence, k, vocab_index):
    sequence = str(sequence).upper()
    counts = Counter()

    for i in range(len(sequence) - k + 1):
        kmer = sequence[i:i + k]
        if all(base in "ACGT" for base in kmer):
            counts[kmer] += 1

    total = sum(counts.values())
    vector = np.zeros(len(vocab_index), dtype=np.float32)

    if total > 0:
        for kmer, count in counts.items():
            vector[vocab_index[kmer]] = count / total

    return vector


def build_features(sequences, k_sizes):
    feature_blocks = []

    for k in k_sizes:
        print(f"  generating k={k} features...")

        vocab = generate_all_kmers(k)
        vocab_index = {kmer: idx for idx, kmer in enumerate(vocab)}

        X_k = np.vstack([
            kmer_frequency_vector(seq, k, vocab_index)
            for seq in sequences
        ])

        print(f"  k={k} shape: {X_k.shape}")
        feature_blocks.append(X_k)

    return np.concatenate(feature_blocks, axis=1)


# ----------------------------------------------------------------------
# 2. Models (hyperparameters as in the original script; random_state
#    is set to the training seed)
# ----------------------------------------------------------------------
def get_models(seed):
    models = {
        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=3000,
                n_jobs=-1,
                random_state=seed,
            )
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            n_jobs=-1,
            random_state=seed,
        ),
    }

    if HAS_XGBOOST:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            objective="multi:softprob",
            eval_metric="mlogloss",
            n_jobs=-1,
            random_state=seed,
        )
    else:
        print("xgboost not installed, skipping XGBoost.")

    return models


# ----------------------------------------------------------------------
# 3. Metrics (same as for the neural models)
# ----------------------------------------------------------------------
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


def report(tag, model_name, seeds, P, y_true, class_names, out_dir, rows):
    """Print and save per-seed, mean +/- sd and ensemble results."""
    per_seed = pd.DataFrame([compute_metrics(y_true, P[i])
                             for i in range(len(seeds))])
    per_seed.insert(0, 'seed', seeds)

    print(f"\n  {model_name} | {tag} | n = {len(y_true)}")
    print(per_seed.round(4).to_string(index=False))

    row = {'model': model_name, 'set': tag, 'n': len(y_true)}
    for col in ('accuracy', 'macro_F1', 'MCC', 'AUC_macro'):
        m, s = per_seed[col].mean(), per_seed[col].std()
        row[col] = f"{m:.4f} +/- {s:.4f}"
    print("    mean +/- sd: " + "  ".join(
        f"{c} {row[c]}" for c in ('accuracy', 'macro_F1', 'MCC')))

    mean_probs = P.mean(0)
    for col, val in compute_metrics(y_true, mean_probs).items():
        row[f'ens_{col}'] = round(float(val), 4)
    print(f"    ensemble:    accuracy {row['ens_accuracy']}  "
          f"macro_F1 {row['ens_macro_F1']}  MCC {row['ens_MCC']}")

    # Identical predictions across all seeds indicate a deterministic learner.
    if len(P) > 1 and all(np.array_equal(P[0], P[i]) for i in range(1, len(P))):
        print("    (predictions identical across seeds -- learner is deterministic)")

    per_seed.to_csv(os.path.join(out_dir, f'{model_name}_{tag}_per_seed.csv'),
                    index=False)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, mean_probs.argmax(1),
        labels=np.arange(len(class_names)), zero_division=0)
    pd.DataFrame({'Class': class_names, 'Precision': precision,
                  'Recall': recall, 'F1-Score': f1, 'Support': support}).to_csv(
        os.path.join(out_dir, f'{model_name}_{tag}_per_class.csv'), index=False)

    pd.DataFrame(confusion_matrix(y_true, mean_probs.argmax(1),
                                  labels=np.arange(len(class_names))),
                 index=class_names, columns=class_names).to_csv(
        os.path.join(out_dir, f'{model_name}_{tag}_confusion_matrix.csv'))

    np.save(os.path.join(out_dir, f'{model_name}_{tag}_probs.npy'), P)
    rows.append(row)


# ----------------------------------------------------------------------
# 4. Main
# ----------------------------------------------------------------------
def main(train_path, external_paths, seeds, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    # ---------------------------------------------------- training data
    print(f"Loading {train_path}")
    train_df = pd.read_csv(train_path)
    sequences = train_df["Sequence"].astype(str).str.upper().values
    labels = train_df["Organism_Name"].values

    label_encoder = LabelEncoder()
    y_all = label_encoder.fit_transform(labels)
    class_names = label_encoder.classes_.tolist()

    print(f"{len(train_df)} sequences | {len(class_names)} classes")

    print("\nBuilding training features (this takes a few minutes)...")
    X_all = build_features(sequences, K_SIZES)

    # Same stratified split as the neural pipeline, same split seed.
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_all,
    )
    print(f"\nTrain {X_train.shape} | internal holdout {X_test.shape}")

    with open(os.path.join(out_dir, 'label_classes.json'), 'w') as f:
        json.dump(class_names, f)

    # ---------------------------------------------------- external data
    external = {}
    for path in external_paths:
        if not os.path.exists(path):
            print(f"{path} not found, skipping")
            continue
        df = pd.read_csv(path)
        tag = os.path.splitext(os.path.basename(path))[0]

        unknown = set(df["Organism_Name"]) - set(class_names)
        if unknown:
            print(f"{tag}: labels not seen in training, dropped: {sorted(unknown)}")
            df = df[df["Organism_Name"].isin(class_names)].reset_index(drop=True)

        print(f"\nBuilding features for {tag} ({len(df)} sequences)...")
        external[tag] = (
            build_features(df["Sequence"].astype(str).str.upper().values, K_SIZES),
            label_encoder.transform(df["Organism_Name"].values),
        )

    # ---------------------------------------------------- fit each seed
    # probs[model][tag] -> list of (n, C) arrays, one per seed
    probs = {}

    for seed in seeds:
        print(f"\n{'=' * 62}\nSeed {seed}\n{'=' * 62}")
        for model_name, model in get_models(seed).items():
            print(f"  fitting {model_name}...")
            model.fit(X_train, y_train)

            store = probs.setdefault(model_name, {})
            store.setdefault('internal', []).append(model.predict_proba(X_test))
            for tag, (Xe, _) in external.items():
                store.setdefault(tag, []).append(model.predict_proba(Xe))

    # ---------------------------------------------------- report
    rows = []
    for model_name, store in probs.items():
        print(f"\n{'=' * 62}\n{model_name}\n{'=' * 62}")
        report('internal', model_name, seeds, np.stack(store['internal']),
               y_test, class_names, out_dir, rows)
        for tag, (_, ye) in external.items():
            report(tag, model_name, seeds, np.stack(store[tag]),
                   ye, class_names, out_dir, rows)

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(out_dir, 'ml_summary.csv'), index=False)

    print(f"\n{'=' * 62}\nSummary\n{'=' * 62}")
    print(summary.to_string(index=False))
    print(f"\nSaved to {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Classical ML baselines under the same split and "
                    "multi-seed protocol as the neural models.")
    parser.add_argument("--train_path", type=str,
                        default="Flavi_training_data_dedup.csv")
    parser.add_argument("--external", type=str, nargs='+', default=[],
                        help="External validation CSV files.")
    parser.add_argument("--seeds", type=int, nargs='+', default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", type=str, default="results_ml")

    args = parser.parse_args()
    main(args.train_path, args.external, args.seeds, args.out)
