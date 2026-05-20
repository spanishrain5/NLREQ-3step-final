from datetime import datetime
import json
from pathlib import Path
from typing import Dict, Any

import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
)

torch.set_float32_matmul_precision("high")

MODEL_NAME = "microsoft/deberta-v3-small"
TRAIN_FILE = "data/processed/step3_type_cls_FR_NFR/train.jsonl"
EVAL_FILE = "data/processed/step3_type_cls_FR_NFR/eval.jsonl"
OUTPUT_DIR = "models/step3_type_cls"

MAX_LENGTH = 384

LABEL2ID = {
    "functional": 0,
    "non-functional": 1,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def safe_div(n: float, d: float) -> float:
    return n / d if d != 0 else 0.0


def compute_binary_metrics(preds: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    preds = np.asarray(preds)
    labels = np.asarray(labels)

    tp = int(((preds == 1) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())

    accuracy = float((preds == labels).mean())

    fr_tp = tn
    fr_fp = fn
    fr_fn = fp

    fr_precision = safe_div(fr_tp, fr_tp + fr_fp)
    fr_recall = safe_div(fr_tp, fr_tp + fr_fn)
    fr_f1 = safe_div(2 * fr_precision * fr_recall, fr_precision + fr_recall)

    nfr_precision = safe_div(tp, tp + fp)
    nfr_recall = safe_div(tp, tp + fn)
    nfr_f1 = safe_div(2 * nfr_precision * nfr_recall, nfr_precision + nfr_recall)

    macro_precision = (fr_precision + nfr_precision) / 2
    macro_recall = (fr_recall + nfr_recall) / 2
    macro_f1 = (fr_f1 + nfr_f1) / 2

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "functional_precision": fr_precision,
        "functional_recall": fr_recall,
        "functional_f1": fr_f1,
        "nonfunctional_precision": nfr_precision,
        "nonfunctional_recall": nfr_recall,
        "nonfunctional_f1": nfr_f1,
        "tp_nonfunctional": tp,
        "tn_functional": tn,
        "fp_nonfunctional": fp,
        "fn_nonfunctional": fn,
    }


def main():
    data_files = {"train": TRAIN_FILE, "eval": EVAL_FILE}
    raw_datasets = load_dataset("json", data_files=data_files)

    def encode_label(example: Dict[str, Any]) -> Dict[str, Any]:
        label = example["label"]
        if label not in LABEL2ID:
            raise ValueError(f"Unknown label: {label}")
        if not example["text"].strip():
            raise ValueError("Found empty text example")
        example["labels"] = LABEL2ID[label]
        return example

    raw_datasets = raw_datasets.map(encode_label)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def preprocess_function(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False,
        )

    processed_datasets = raw_datasets.map(
        preprocess_function,
        batched=True,
        remove_columns=[c for c in raw_datasets["train"].column_names if c != "labels"],
    )

    train_dataset = processed_datasets["train"]
    eval_dataset = processed_datasets["eval"]

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        torch_dtype=torch.float32,
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred

        if np.isnan(logits).any():
            print("WARNING: NaN logits detected in compute_metrics")

        preds = np.argmax(logits, axis=-1)
        return compute_binary_metrics(preds, labels)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="steps",
        save_strategy="steps",
        logging_strategy="steps",
        eval_steps=20,
        save_steps=20,
        logging_steps=20,
        num_train_epochs=6,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=2.6e-5,
        warmup_ratio=0.022,
        weight_decay=0.079,
        max_grad_norm=1.0,
        fp16=False,
        bf16=True,
        tf32=True,
        report_to=[],
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Saved model to: {OUTPUT_DIR}")

    with open(Path(OUTPUT_DIR) / "log_history.json", "w") as f:
        json.dump(trainer.state.log_history, f)

    metrics = trainer.evaluate()
    print("\nFINAL METRICS")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    pred_output = trainer.predict(eval_dataset)
    logits = pred_output.predictions
    gold_ids = pred_output.label_ids
    pred_ids = np.argmax(logits, axis=-1)

    log_path = Path(OUTPUT_DIR) / "log_history.json"
    
    with open(log_path, "w") as f:
        json.dump(trainer.state.log_history, f)

    np.savez(
        Path(OUTPUT_DIR) / "predictions.npz",
        preds=pred_ids,
        labels=gold_ids
    )

    raw_eval = load_dataset("json", data_files={"eval": EVAL_FILE})["eval"]

    if np.isnan(logits).any():
        print("WARNING: final logits contain NaN")
    else:
        probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
        nfr_probs = probs[:, 1]
        print("Mean P(non-functional) for gold functional:",
              float(nfr_probs[np.array(gold_ids) == 0].mean()) if np.any(np.array(gold_ids) == 0) else None)
        print("Mean P(non-functional) for gold non-functional:",
              float(nfr_probs[np.array(gold_ids) == 1].mean()) if np.any(np.array(gold_ids) == 1) else None)
        print("Max P(non-functional):", float(nfr_probs.max()))
        print("Min P(non-functional):", float(nfr_probs.min()))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = Path(OUTPUT_DIR) / f"eval_report_{timestamp}.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("STEP 3 TYPE CLASSIFICATION EVAL REPORT\n")
        f.write("=" * 80 + "\n")
        f.write(f"Model: {MODEL_NAME}\n")
        f.write(f"Train file: {TRAIN_FILE}\n")
        f.write(f"Eval file: {EVAL_FILE}\n")
        f.write(f"Output dir: {OUTPUT_DIR}\n")
        f.write(f"Max length: {MAX_LENGTH}\n")
        f.write("=" * 80 + "\n\n")

        f.write("SUMMARY METRICS\n")
        f.write("=" * 80 + "\n")
        for k, v in metrics.items():
            if k.startswith("eval_"):
                f.write(f"{k}: {v}\n")
        f.write("\n")

        f.write("PER-EXAMPLE RESULTS\n")
        f.write("=" * 80 + "\n")

        for i in range(len(raw_eval)):
            text = raw_eval[i]["text"]
            gold_label = ID2LABEL[int(gold_ids[i])]
            pred_label = ID2LABEL[int(pred_ids[i])]
            correct = pred_label == gold_label

            f.write("-" * 80 + "\n")
            f.write(f"Example {i}\n")
            f.write(f"CORRECT: {'YES' if correct else 'NO'}\n")
            f.write(f"GOLD: {gold_label}\n")
            f.write(f"PRED: {pred_label}\n\n")
            f.write("TEXT:\n")
            f.write(text + "\n\n")

    print(f"Saved eval report to: {report_path}")


if __name__ == "__main__":
    main()