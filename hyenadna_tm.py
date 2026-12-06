"""
hyenadna_tm.py

Fine-tunes the pretrained HyenaDNA model (LongSafari/hyenadna-small-32k-seqlen-hf)
for flavivirus classification (HyenaDNA-TM) and evaluates it on the internal
held-out set and the external validation sets.

The backbone output is summarised by masked max pooling over all sequence
positions (padding excluded) and passed to a linear classification layer.

Data:
    train_10_dedup.csv / test_10_dedup.csv are the same stratified 80/20 split
    (split seed 5691) used for all other models; see make_split() below.
    10% of the training partition is held out for validation (split seed 5691).

Usage:
    python hyenadna_tm.py --data_path Flavi_training_data_dedup.csv --seed 0 \
        --external flavi_raw_test_70_90_dedup.csv \
                   flavi_raw_test_50_70_dedup.csv \
                   flavi_raw_test_20_50_dedup.csv \
        --out results_hyenadna

Requires transformers < 5 (pip install "transformers<5").
"""

import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import Dataset
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import (AutoModel, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments)

MODEL_NAME = "LongSafari/hyenadna-small-32k-seqlen-hf"
MAX_SEQ_LEN = 11245   # longest sequence (11,244 nt) + 1, so nothing is truncated
SPLIT_SEED = 5691


# ----------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------
def make_split(data_path):
    """Stratified 80/20 split, identical to the one used for all other models."""
    df = pd.read_csv(data_path)
    df = df[df['Sequence'].astype(str).str.len() <= 11500].copy()
    df = df.drop(columns=['Unnamed: 0'], errors='ignore')
    train_df, test_df = train_test_split(
        df, test_size=0.20, stratify=df['Organism_Name'], random_state=SPLIT_SEED)
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


# ----------------------------------------------------------------------
# 2. Model: HyenaDNA backbone with masked pooling and a linear classifier
# ----------------------------------------------------------------------
class HyenaPoolClassifier(nn.Module):
    def __init__(self, model_name, num_labels, pad_id, pooling="max"):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.pad_id, self.pooling = pad_id, pooling
        self.classifier = nn.Linear(self.backbone.config.d_model, num_labels)

    def forward(self, input_ids, labels=None, **kwargs):
        h = self.backbone(input_ids=input_ids)[0]               # (B, L, d_model)
        mask = (input_ids != self.pad_id).unsqueeze(-1)
        if self.pooling == "max":
            pooled = h.masked_fill(~mask, float("-inf")).max(dim=1).values
        else:
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        logits = self.classifier(pooled)
        loss = nn.functional.cross_entropy(logits, labels) if labels is not None else None
        return {"loss": loss, "logits": logits}


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds),
            "f1": f1_score(labels, preds, average='weighted'),
            "mcc": matthews_corrcoef(labels, preds)}


# ----------------------------------------------------------------------
# 3. Evaluation
# ----------------------------------------------------------------------
def predict_probs(model, tokenizer, seqs, device):
    model.eval()
    probs = []
    for s in seqs:
        enc = tokenizer(s, max_length=MAX_SEQ_LEN, truncation=True,
                        return_tensors='pt').to(device)
        with torch.no_grad():
            logits = model(input_ids=enc['input_ids'])['logits'].cpu().numpy()
        probs.append(softmax(logits, axis=1)[0])
    return np.stack(probs)


def metrics(y, p):
    return {'Accuracy': accuracy_score(y, p),
            'F1 (macro)': f1_score(y, p, average='macro'),
            'MCC': matthews_corrcoef(y, p)}


# ----------------------------------------------------------------------
# 4. Main
# ----------------------------------------------------------------------
def main(data_path, external_paths, seed, out_dir):
    out_dir = os.path.join(out_dir, f'seed{seed}')
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_df, test_df = make_split(data_path)
    for d in (train_df, test_df):
        d['Sequence'] = d['Sequence'].astype(str).str.upper()

    label_encoder = LabelEncoder()
    train_df['labels'] = label_encoder.fit_transform(train_df['Organism_Name'])
    test_df['labels'] = label_encoder.transform(test_df['Organism_Name'])
    num_labels = len(label_encoder.classes_)

    train_df, val_df = train_test_split(
        train_df, test_size=0.1, random_state=SPLIT_SEED, stratify=train_df['labels'])
    print(f"Train {len(train_df)} | validation {len(val_df)} | test {len(test_df)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.padding_side = "right"

    def tokenize(examples):
        return tokenizer(examples['Sequence'], max_length=MAX_SEQ_LEN, truncation=True)

    def to_dataset(d):
        ds = Dataset.from_pandas(d[['Sequence', 'labels']].reset_index(drop=True))
        return ds.map(tokenize, batched=True, remove_columns=['Sequence'])

    model = HyenaPoolClassifier(MODEL_NAME, num_labels, tokenizer.pad_token_id).to(device)

    args = TrainingArguments(
        output_dir=os.path.join(out_dir, 'checkpoints'),
        eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        learning_rate=3e-5, per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=4, num_train_epochs=3, weight_decay=0.01,
        logging_steps=100, report_to="none", save_safetensors=False, seed=seed,
    )
    trainer = Trainer(
        model=model, args=args,
        train_dataset=to_dataset(train_df), eval_dataset=to_dataset(val_df),
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    res = trainer.train()
    print(f"Training time (s): {res.metrics['train_runtime']:.1f}")
    pd.DataFrame(trainer.state.log_history).to_csv(
        os.path.join(out_dir, 'training_log.csv'), index=False)
    torch.save(model.state_dict(), os.path.join(out_dir, 'model.pt'))

    sets = {'internal': test_df}
    for path in external_paths:
        sets[os.path.splitext(os.path.basename(path))[0]] = pd.read_csv(path)

    rows = []
    for name, df in sets.items():
        y = label_encoder.transform(df['Organism_Name'])
        probs = predict_probs(model, tokenizer,
                              df['Sequence'].astype(str).str.upper().tolist(), device)
        np.save(os.path.join(out_dir, f'{name}_probs.npy'), probs)
        np.save(os.path.join(out_dir, f'{name}_labels.npy'), y)
        m = metrics(y, probs.argmax(1))
        rows.append({'Dataset': name, 'N': len(df), **m})
        print(f"{name:32s} N={len(df):5d} | Acc {m['Accuracy']:.4f} | "
              f"F1 macro {m['F1 (macro)']:.4f} | MCC {m['MCC']:.4f}")

    pd.DataFrame(rows).to_csv(os.path.join(out_dir, 'summary.csv'), index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Fine-tune and evaluate HyenaDNA-TM for flavivirus classification.")
    parser.add_argument('--data_path', type=str, default='Flavi_training_data_dedup.csv')
    parser.add_argument('--external', type=str, nargs='+', default=[],
                        help='External validation CSV files.')
    parser.add_argument('--seed', type=int, default=0, help='Training seed.')
    parser.add_argument('--out', type=str, default='results_hyenadna')
    args = parser.parse_args()
    main(args.data_path, args.external, args.seed, args.out)