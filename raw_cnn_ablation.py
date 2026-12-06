"""
Nucleotide-level CNN (ntCNN), used as an ablation baseline for DiCNN-UniK.
The architecture follows DiCNN-UniK, but the k-mer tokenization is removed:
each base is represented either as a one-hot vector or through a learned embedding.
Kernel sizes are given in bases rather than k-mer tokens and are therefore wider.
Data splitting and training settings are the same as in train_and_evaluate.py.

Example:
python raw_cnn_ablation.py --data_path Flavi_training_data_dedup.csv --representation embedding --seed 0
"""

import os
os.environ["TF_DETERMINISTIC_OPS"] = "1"  # must be set before importing tensorflow

import json
import random
import argparse
from itertools import cycle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, GlobalMaxPooling1D, Dense, Dropout, concatenate, Embedding

from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, auc, roc_auc_score,
    precision_recall_fscore_support, matthews_corrcoef,
)

# --- Configuration (same protocol as train_and_evaluate.py / ml_baseline_flavivirus.py) ---
DATA_PATH = 'Flavi_training_data_dedup.csv'
TEST_SIZE = 0.2
RANDOM_STATE = 5691          # split seed (fixed, same train/test for all runs)
DEFAULT_TRAIN_SEED = 0       # training seed (weights init, batch shuffling)
MODEL_NAME = 'RawCNN_Ablation'
EPOCHS = 10
BATCH_SIZE = 32


def set_seed(seed):
    """Fix all sources of randomness for reproducible training."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

NUCLEOTIDES = ['A', 'C', 'G', 'T']
NUM_CHANNELS = len(NUCLEOTIDES) + 1  # +1 "ambiguous / N / other" channel for one-hot

# Integer vocab for the embedding representation: 0 is reserved for
# padding (so pad_sequences-style post-padding with 0 works normally),
# 1-4 are A/C/G/T, 5 is "ambiguous / N / other".
BASE_TO_INT = {b: i + 1 for i, b in enumerate(NUCLEOTIDES)}
EMBED_VOCAB_SIZE = len(NUCLEOTIDES) + 2  # +1 ambiguous, +1 padding index 0
DEFAULT_EMBED_DIM = 16


# ----------------------------------------------------------------------
# 1. Nucleotide-level encoding (one-hot or integer indices, no k-mers)
# ----------------------------------------------------------------------

def one_hot_encode_sequence(sequence, max_len):
    """
    Encode a single DNA sequence as a (max_len, NUM_CHANNELS) one-hot
    tensor. Sequences longer than max_len are truncated; shorter ones
    are post-padded with all-zero rows (same padding convention as
    pad_sequences(..., padding='post') in the rest of the pipeline).
    """
    encoding = np.zeros((max_len, NUM_CHANNELS), dtype=np.float32)
    seq = sequence.upper()[:max_len]
    for i, base in enumerate(seq):
        if base in NUCLEOTIDES:
            encoding[i, NUCLEOTIDES.index(base)] = 1.0
        else:
            encoding[i, NUM_CHANNELS - 1] = 1.0  # N / ambiguous base
    return encoding


def build_onehot_tensor(sequences, max_len):
    print(f"One-hot encoding {len(sequences)} sequences at max_len={max_len} "
          f"(shape per sample: {max_len} x {NUM_CHANNELS})...")
    return np.stack([one_hot_encode_sequence(seq, max_len) for seq in sequences])


def integer_encode_sequence(sequence, max_len):
    """
    Encode a single DNA sequence as a (max_len,) integer array for an
    Embedding layer. 0 = padding, 1-4 = A/C/G/T, 5 = ambiguous/other.
    Still single-base resolution -- this is NOT k-mer tokenization.
    """
    encoding = np.zeros((max_len,), dtype=np.int32)
    seq = sequence.upper()[:max_len]
    for i, base in enumerate(seq):
        encoding[i] = BASE_TO_INT.get(base, EMBED_VOCAB_SIZE - 1)
    return encoding


def build_integer_tensor(sequences, max_len):
    print(f"Integer-encoding {len(sequences)} sequences at max_len={max_len} "
          f"for embedding lookup (vocab_size={EMBED_VOCAB_SIZE})...")
    return np.stack([integer_encode_sequence(seq, max_len) for seq in sequences])


# ----------------------------------------------------------------------
# 2. Model: single nucleotide-level input with the DiCNN-UniK head.
#    'onehot':    one-hot input is passed directly to the Conv1D layers.
#    'embedding': integer indices are mapped through a learned Embedding.
# ----------------------------------------------------------------------
def build_raw_cnn_model(max_len, num_classes, representation='onehot',
                         filters_per_conv=256, kernel_sizes_conv=(8, 12, 20),
                         embedding_dim=DEFAULT_EMBED_DIM):
    if representation == 'onehot':
        input_layer = Input(shape=(max_len, NUM_CHANNELS), name='raw_sequence_input')
        conv_input = input_layer
    elif representation == 'embedding':
        input_layer = Input(shape=(max_len,), name='raw_sequence_input')
        conv_input = Embedding(
            input_dim=EMBED_VOCAB_SIZE,
            output_dim=embedding_dim,
            name='nucleotide_embedding',
        )(input_layer)
    else:
        raise ValueError(f"Unknown representation: {representation!r}")

    conv_outputs = []
    for i, kernel_size in enumerate(kernel_sizes_conv):
        conv = Conv1D(filters=filters_per_conv, kernel_size=kernel_size,
                       activation='relu', name=f'conv1d_{i}')(conv_input)
        pool = GlobalMaxPooling1D(name=f'global_max_pooling1d_{i}')(conv)
        conv_outputs.append(pool)

    merged = concatenate(conv_outputs, name='merged_conv_features') if len(conv_outputs) > 1 else conv_outputs[0]

    x = Dense(512, activation='relu', name='dense')(merged)
    x = Dropout(0.5, name='dropout')(x)
    x = Dense(256, activation='relu', name='dense_1')(x)
    x = Dropout(0.5, name='dropout_1')(x)

    output_layer = Dense(num_classes, activation='softmax', name='output_classification')(x)

    model_name = f'{MODEL_NAME}_{representation}'
    return Model(inputs=input_layer, outputs=output_layer, name=model_name)


# ----------------------------------------------------------------------
# 3. Metrics and plots (same evaluation as for all other models)
# ----------------------------------------------------------------------

def calculate_metrics(model_name, y_true, y_pred, y_pred_proba, class_names):
    print(f"\n--- Statistical Classification Metrics: {model_name} ---")

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(len(class_names)), zero_division=0
    )
    prf_df = pd.DataFrame({
        'Class': class_names, 'Precision': precision, 'Recall': recall,
        'F1-Score': f1, 'Support': support,
    })
    print(prf_df.round(4).to_string(index=False))

    mcc = matthews_corrcoef(y_true, y_pred)
    print(f"\nMatthews Correlation Coefficient (MCC): {mcc:.4f}")

    try:
        auc_macro = roc_auc_score(y_true, y_pred_proba, multi_class="ovr", average="macro")
        auc_micro = roc_auc_score(y_true, y_pred_proba, multi_class="ovr", average="micro")
    except ValueError as e:
        auc_macro = auc_micro = np.nan
        print(f"AUC-ROC skipped: {e}")

    print(f"AUC-ROC Macro: {auc_macro:.4f}")
    print(f"AUC-ROC Micro: {auc_micro:.4f}")

    return {
        'model': model_name,
        'accuracy': float(np.mean(y_true == y_pred)),
        'mcc': float(mcc),
        'auc_macro': float(auc_macro),
        'auc_micro': float(auc_micro),
        'per_class': prf_df.to_dict(orient='records'),
    }


def plot_confusion_matrix(model_name, y_true, y_pred, class_names, output_dir):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(12, 10))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='d', xticks_rotation='vertical')
    ax.set_title(f'{model_name} Test Set Confusion Matrix', fontsize=16)
    plt.tight_layout()

    base = os.path.join(output_dir, f'{model_name}_testcm')
    plt.savefig(f'{base}.pdf', bbox_inches='tight')
    plt.savefig(f'{base}.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_roc_curve(model_name, y_true, y_pred_proba, class_names, output_dir):
    y_true_bin = label_binarize(y_true, classes=np.arange(len(class_names)))
    n_classes = y_true_bin.shape[1]

    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), y_pred_proba.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_classes
    fpr["macro"], tpr["macro"] = all_fpr, mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

    plt.figure(figsize=(12, 10))
    colors = cycle(plt.cm.tab10.colors)
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                  label=f'{class_names[i]} (AUC = {roc_auc[i]:.2f})')
    plt.plot(fpr["micro"], tpr["micro"], color='deeppink', linestyle=':', linewidth=3,
              label=f'Micro-average ROC (AUC = {roc_auc["micro"]:.2f})')
    plt.plot(fpr["macro"], tpr["macro"], color='navy', linestyle='--', linewidth=3,
              label=f'Macro-average ROC (AUC = {roc_auc["macro"]:.2f})')
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Chance')
    plt.xlim([-0.01, 1.0]); plt.ylim([0.0, 1.01])
    plt.xlabel('False Positive Rate', fontsize=16)
    plt.ylabel('True Positive Rate', fontsize=16)
    plt.title(f'{model_name} Multi-Class AUC-ROC Curve', fontsize=18)
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()

    base = os.path.join(output_dir, f'{model_name}_roc_curve')
    plt.savefig(f'{base}.pdf', bbox_inches='tight')
    plt.savefig(f'{base}.png', dpi=300, bbox_inches='tight')
    plt.close()


# ----------------------------------------------------------------------
# 4. Main
# ----------------------------------------------------------------------
def main(data_path, representation, epochs, batch_size, kernel_sizes, filters,
          embedding_dim, output_dir, seed):

    set_seed(seed)
    print(f"Training seed: {seed} | Split seed: {RANDOM_STATE}")

    # One directory per training seed, so repeated runs do not overwrite
    # each other. The naming matches train_and_evaluate.py, so that
    # analyze_seeds.py and the aggregation scripts work unchanged.
    model_name = f'{MODEL_NAME}_{representation}'
    output_dir = f'{output_dir}_seed{seed}_artifacts'
    os.makedirs(output_dir, exist_ok=True)

    try:
        df = pd.read_csv(data_path)
    except FileNotFoundError:
        print(f"Error: Data file not found at {data_path}")
        return

    sequences = df['Sequence'].astype(str).tolist()
    labels = df['Organism_Name'].tolist()
    max_len = max(len(s) for s in sequences)

    print(f"Total sequences: {len(sequences)} | max_len: {max_len}")

    label_encoder = LabelEncoder()
    y_int = label_encoder.fit_transform(labels)
    class_names = label_encoder.classes_.tolist()
    num_classes = len(class_names)
    print(f"Classes ({num_classes}): {class_names}")

    # --- Encode sequences: fixed one-hot, or learned embedding, no k-mers ---
    if representation == 'onehot':
        X = build_onehot_tensor(sequences, max_len)
    elif representation == 'embedding':
        X = build_integer_tensor(sequences, max_len)
    else:
        raise ValueError(f"Unknown representation: {representation!r}")

    y_onehot = tf.keras.utils.to_categorical(y_int, num_classes=num_classes)

    # Same stratified 80/20 split as for all other models
    X_train, X_test, y_train, y_test, y_train_int, y_test_int = train_test_split(
        X, y_onehot, y_int,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_int,
    )
    print(f"Train: {X_train.shape} | Test: {X_test.shape}")

    model = build_raw_cnn_model(max_len, num_classes, representation=representation,
                                 filters_per_conv=filters, kernel_sizes_conv=kernel_sizes,
                                 embedding_dim=embedding_dim)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()

    # No class weighting, as in DiCNN-UniK training, so that only the
    # input representation differs between the two models.

    print(f"\nTraining raw CNN ({representation} representation)...")
    model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_test, y_test),
        verbose=1,
    )

    y_pred_proba = model.predict(X_test, verbose=1)
    y_pred_classes = np.argmax(y_pred_proba, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)

    metrics = calculate_metrics(model_name, y_true_classes, y_pred_classes, y_pred_proba, class_names)
    plot_confusion_matrix(model_name, y_true_classes, y_pred_classes, class_names, output_dir)
    plot_roc_curve(model_name, y_true_classes, y_pred_proba, class_names, output_dir)

    with open(os.path.join(output_dir, f'{model_name}_results.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    # Fixed file name inside the per-seed directory.

    model_path = os.path.join(output_dir, 'model.h5')
    if os.path.exists(model_path):
        print(f"WARNING: overwriting existing model at {model_path}")
    model.save(model_path)
    print(f"Model saved to {model_path}")

    with open(os.path.join(output_dir, 'label_classes.json'), 'w') as f:
        json.dump(class_names, f)

    # Save per-seed test-set probabilities, so that metrics can be
    # recomputed later without retraining. Same format as
    # train_and_evaluate.py, so analyze_seeds.py reads these directly.
    np.save(os.path.join(output_dir, 'test_probs.npy'), y_pred_proba)
    np.save(os.path.join(output_dir, 'test_labels.npy'), y_true_classes)

    run_summary = {
        'model_name': model_name,
        'representation': representation,
        'data_path': data_path,
        'train_seed': seed,
        'split_seed': RANDOM_STATE,
        'n_total': int(len(sequences)),
        'n_train': int(X_train.shape[0]),
        'n_test': int(X_test.shape[0]),
        'internal_test_accuracy': metrics['accuracy'],
        'internal_test_mcc': metrics['mcc'],
    }
    with open(os.path.join(output_dir, 'run_summary.json'), 'w') as f:
        json.dump(run_summary, f, indent=2)

    print(f"\nAblation complete ({representation}). Artifacts saved to {output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Raw (k-mer-free) CNN ablation for Flavivirus classification -- "
                    "one-hot or nucleotide-embedding input representation."
    )
    parser.add_argument('--data_path', type=str, default=DATA_PATH)
    parser.add_argument('--representation', type=str, choices=['onehot', 'embedding'],
                         default='onehot',
                         help="Input representation: fixed one-hot, or learned "
                              "single-base embedding (still no k-mers in either case).")
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE)
    parser.add_argument('--kernel_sizes', type=int, nargs='+', default=[8, 12, 20],
                         help='Conv1D kernel sizes, in BASES (not k-mer tokens).')
    parser.add_argument('--filters', type=int, default=256)
    parser.add_argument('--embedding_dim', type=int, default=DEFAULT_EMBED_DIM,
                         help="Only used when --representation embedding.")
    parser.add_argument('--output_dir', type=str, default='RawCNN',
                         help="Prefix for the per-seed artifact directories, "
                              "which are named <prefix>_seed<N>_artifacts.")
    parser.add_argument('--seed', type=int, default=DEFAULT_TRAIN_SEED,
                         help='Random seed for model training.')

    args = parser.parse_args()
    main(args.data_path, args.representation, args.epochs, args.batch_size,
         args.kernel_sizes, args.filters, args.embedding_dim, args.output_dir,
         args.seed)
