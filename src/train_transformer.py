"""
Transformer fine-tuning for Arabic medical question classification.

*** NOT EXECUTED IN THIS SANDBOX *** — this container cannot reach
huggingface.co to download model weights/tokenizer, and there is no real
dataset yet. This script is complete and correct to the best of my
knowledge of the `transformers` API, but has NOT been run or debugged
against a live environment. Treat first execution on your machine as a
validation step, not a guaranteed one-shot success — check the printed
metrics and logs carefully.

Model choice: AraBERT (aubmindlab/bert-base-arabertv2) by default —
purpose-built for Arabic (custom pre-segmentation + Arabic-specific
vocab), strong published results on Arabic classification tasks, and a
manageable ~135M parameters for a single-GPU or even CPU (slow) fine-tune.
MARBERT is a documented alternative (trained on Arabic tweets/dialectal
text — worth comparing if your scraped questions are colloquial rather
than formal MSA). Swap MODEL_NAME below to compare.

Run:
    pip install transformers torch datasets scikit-learn pyyaml
    python -m src.train --config config.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_dataset_jsonl(path: Path) -> tuple[list[str], list[str]]:
    """Expects data/processed/{split}.jsonl with {"question": ..., "category": ...}
    per line — the output of the preprocessing pipeline, NOT the synthetic
    placeholder data used elsewhere in this repo for demo purposes."""
    questions, labels = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            questions.append(row["question"])
            labels.append(row["category"])
    return questions, labels


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    precision, recall, f1_macro, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    f1_weighted = f1_score(labels, preds, average="weighted", zero_division=0)
    acc = accuracy_score(labels, preds)
    return {
        "accuracy": acc,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": f1_macro,
        "weighted_f1": f1_weighted,
    }


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    set_seed(cfg.get("seed", 42))

    model_name = cfg["model_name"]
    max_length = cfg.get("max_length", 128)

    train_path = PROJECT_ROOT / "data" / "processed" / "train.jsonl"
    val_path = PROJECT_ROOT / "data" / "processed" / "val.jsonl"

    if not train_path.exists():
        raise FileNotFoundError(
            f"{train_path} not found. Run the scraping + preprocessing pipeline "
            "first to produce data/processed/{train,val,test}.jsonl — this script "
            "intentionally does not fall back to synthetic placeholder data, "
            "since a real transformer fine-tune on 40 rows would be meaningless."
        )

    train_q, train_y = load_dataset_jsonl(train_path)
    val_q, val_y = load_dataset_jsonl(val_path)

    categories = sorted(set(train_y) | set(val_y))
    label2id = {c: i for i, c in enumerate(categories)}
    id2label = {i: c for c, i in label2id.items()}

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length, padding="max_length")

    train_ds = Dataset.from_dict({"text": train_q, "label": [label2id[y] for y in train_y]})
    val_ds = Dataset.from_dict({"text": val_q, "label": [label2id[y] for y in val_y]})
    train_ds = train_ds.map(tokenize, batched=True)
    val_ds = val_ds.map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(categories), id2label=id2label, label2id=label2id
    )

    args = TrainingArguments(
        output_dir=str(PROJECT_ROOT / "models" / "transformer_checkpoints"),
        learning_rate=float(cfg.get("learning_rate", 2e-5)),
        per_device_train_batch_size=cfg.get("batch_size", 16),
        per_device_eval_batch_size=cfg.get("batch_size", 16),
        num_train_epochs=cfg.get("epochs", 5),
        weight_decay=float(cfg.get("weight_decay", 0.01)),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=20,
        seed=cfg.get("seed", 42),
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    trainer.train()
    final_metrics = trainer.evaluate()
    print("Final validation metrics:", final_metrics)

    best_model_dir = PROJECT_ROOT / "models" / "transformer_best"
    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(str(best_model_dir))
    (best_model_dir / "categories.json").write_text(
        json.dumps(categories, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(PROJECT_ROOT / "config.yaml"))
    args = ap.parse_args()
    main(args.config)
