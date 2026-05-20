from datetime import datetime
import json
from pathlib import Path
from typing import Dict, Any
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]

torch.set_float32_matmul_precision("high")

PROJECT_ROOT = Path("/home/user2/NLREQ")

MODEL_NAME = "microsoft/deberta-v3-small"
TRAIN_FILE = str(PROJECT_ROOT / "data/processed/step1_candidate_cls_v3data/train.jsonl")
EVAL_FILE = str(PROJECT_ROOT / "data/processed/step1_candidate_cls_v3data/eval.jsonl")
OUTPUT_DIR = str(PROJECT_ROOT / "models/step1_candidate_cls_v3data")

MAX_LENGTH = 384

LABEL2ID = {
    "not_requirement": 0,
    "requirement": 1,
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

    req_precision = safe_div(tp, tp + fp)
    req_recall = safe_div(tp, tp + fn)
    req_f1 = safe_div(2 * req_precision * req_recall, req_precision + req_recall)

    nonreq_tp = tn
    nonreq_fp = fn
    nonreq_fn = fp

    nonreq_precision = safe_div(nonreq_tp, nonreq_tp + nonreq_fp)
    nonreq_recall = safe_div(nonreq_tp, nonreq_tp + nonreq_fn)
    nonreq_f1 = safe_div(2 * nonreq_precision * nonreq_recall, nonreq_precision + nonreq_recall)

    macro_precision = (req_precision + nonreq_precision) / 2
    macro_recall = (req_recall + nonreq_recall) / 2
    macro_f1 = (req_f1 + nonreq_f1) / 2

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "requirement_precision": req_precision,
        "requirement_recall": req_recall,
        "requirement_f1": req_f1,
        "not_requirement_precision": nonreq_precision,
        "not_requirement_recall": nonreq_recall,
        "not_requirement_f1": nonreq_f1,
        "tp_requirement": tp,
        "tn_not_requirement": tn,
        "fp_requirement": fp,
        "fn_requirement": fn,
    }
    
def moving_average(values, window_size=5):
    if len(values) < window_size:
        return values
    return np.convolve(values, np.ones(window_size)/window_size, mode='valid')


def plot_training_curves(trainer, output_dir):
    log_history = trainer.state.log_history

    train_steps = []
    train_loss = []

    eval_steps_loss = []
    eval_loss = []

    eval_steps_f1 = []
    eval_f1 = []

    for log in log_history:
        if "loss" in log and "step" in log:
            train_steps.append(log["step"])
            train_loss.append(log["loss"])

        if "eval_loss" in log and "step" in log:
            eval_steps_loss.append(log["step"])
            eval_loss.append(log["eval_loss"])

        if "eval_macro_f1" in log and "step" in log:
            eval_steps_f1.append(log["step"])
            eval_f1.append(log["eval_macro_f1"])

    best_metric = trainer.state.best_metric
    best_step = None

    if trainer.state.best_model_checkpoint is not None:
        try:
            best_step = int(trainer.state.best_model_checkpoint.split("-")[-1])
        except:
            pass

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=False)

    axes[0].plot(train_steps, train_loss, color="tab:blue", label="Train Loss")
    if best_step:
        axes[0].axvline(best_step, linestyle="--", linewidth=1, color="black")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Steps")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].plot(eval_steps_loss, eval_loss, color="tab:orange", label="Eval Loss")
    if best_step:
        axes[1].axvline(best_step, linestyle="--", linewidth=1, color="black")
    axes[1].set_title("Evaluation Loss")
    axes[1].set_xlabel("Steps")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    axes[2].plot(eval_steps_f1, eval_f1, color="tab:green", label="Macro F1")

    if best_step and eval_steps_f1:
        axes[2].axvline(best_step, linestyle="--", linewidth=1, color="black")

        closest_idx = min(
            range(len(eval_steps_f1)),
            key=lambda i: abs(eval_steps_f1[i] - best_step)
        )
        best_f1_value = eval_f1[closest_idx]

        axes[2].scatter(eval_steps_f1[closest_idx], best_f1_value, color="red")

        axes[2].annotate(
            f"{best_metric:.3f}",
            (eval_steps_f1[closest_idx], best_f1_value),
            textcoords="offset points",
            xytext=(5, 5),
        )

    axes[2].set_title("Macro F1")
    axes[2].set_xlabel("Steps")
    axes[2].set_ylabel("F1")
    axes[2].set_ylim(0, 1)
    axes[2].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()

    save_path = Path(output_dir) / "training_summary_horizontal.png"
    plt.savefig(save_path)
    plt.close(fig)

    print(f"Saved combined training figure to: {save_path}")

def plot_confusion_matrices(y_true, y_pred, output_dir):
    cm = confusion_matrix(y_true, y_pred)

    plt.figure()
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        xticklabels=["not_requirement", "requirement"],
        yticklabels=["not_requirement", "requirement"],
        cmap="Blues"
    )
    plt.xlabel("Prognozuoti")
    plt.ylabel("Tikri")
    plt.title("Kandidatų klasifikavimas - DeBERTa-v3")

    save_path_raw = Path(output_dir) / "confusion_matrix_raw.png"
    plt.savefig(save_path_raw)
    plt.close()

    print(f"Saved raw confusion matrix to: {save_path_raw}")

    cm_normalized = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    plt.figure()
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt=".2%",
        xticklabels=["not_requirement", "requirement"],
        yticklabels=["not_requirement", "requirement"],
        cmap="Blues"
    )
    plt.xlabel("Prognozuoti")
    plt.ylabel("Tikri")
    plt.title("Kandidatų klasifikavimas - DeBERTa-v3")

    save_path_norm = Path(output_dir) / "confusion_matrix_normalized.png"
    plt.savefig(save_path_norm)
    plt.close()

    print(f"Saved normalized confusion matrix to: {save_path_norm}")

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

    train_labels = [LABEL2ID[x["label"]] for x in raw_datasets["train"]]
    eval_labels = [LABEL2ID[x["label"]] for x in raw_datasets["eval"]]

    train_req = sum(1 for x in train_labels if x == 1)
    train_nonreq = sum(1 for x in train_labels if x == 0)
    eval_req = sum(1 for x in eval_labels if x == 1)
    eval_nonreq = sum(1 for x in eval_labels if x == 0)

    print("Train label distribution:")
    print(f"  requirement: {train_req}")
    print(f"  not_requirement: {train_nonreq}")
    print("Eval label distribution:")
    print(f"  requirement: {eval_req}")
    print(f"  not_requirement: {eval_nonreq}")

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
            print("WARNING: NaN logits detected")
        preds = np.argmax(logits, axis=-1)
        return compute_binary_metrics(preds, labels)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="steps",
        save_strategy="steps",
        logging_strategy="steps",
        eval_steps = 20,
        save_steps = 20,
        logging_steps = 20,
        num_train_epochs=8,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=1,
        learning_rate=1.2e-05,
        warmup_ratio=0.22,
        weight_decay=0.0026,
        max_grad_norm=1.0,
        fp16=False,
        bf16=True,
        tf32=True,
        report_to=[],
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=3,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        # callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    # trainer.train()

    # trainer.save_model(OUTPUT_DIR)
    # tokenizer.save_pretrained(OUTPUT_DIR)
    
    CHECKPOINT_PATH = Path(OUTPUT_DIR) / "checkpoint-420"
    TEST_FILE = str(PROJECT_ROOT / "data/processed/step1_candidate_cls_test_set/train.jsonl")          
    
    model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT_PATH)

    test_raw = load_dataset("json", data_files=str(TEST_FILE))["train"]

    test_dataset = test_raw.map(
        preprocess_function,
        batched=True,
        remove_columns=test_raw.column_names
    )

    trainer.model = model

    metrics = trainer.evaluate(eval_dataset=test_dataset)
    
    print("\nFINAL METRICS")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    pred_output = trainer.predict(test_dataset)
    
    logits = pred_output.predictions
    gold_ids = np.array(pred_output.label_ids)
    pred_ids = np.argmax(logits, axis=-1)
    
    log_path = Path(OUTPUT_DIR) / "log_history.json"
    with open(log_path, "w") as f:
        json.dump(trainer.state.log_history, f)
    
    print(f"Saved log history to: {log_path}")

    np.savez(
        Path(OUTPUT_DIR) / "predictions.npz",
        preds=pred_ids,
        labels=gold_ids
    )
    
    # plot_training_curves(trainer, OUTPUT_DIR)
    plot_confusion_matrices(gold_ids, pred_ids, OUTPUT_DIR)

    # raw_eval = load_dataset("json", data_files={"eval": EVAL_FILE})["eval"]

    # timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # report_path = Path(OUTPUT_DIR) / f"eval_report_{timestamp}.txt"
    # with open(report_path, "w", encoding="utf-8") as f:
    #     f.write("STEP 1 CANDIDATE CLASSIFICATION EVAL REPORT\n")
    #     f.write("=" * 80 + "\n")
    #     f.write(f"Model: {MODEL_NAME}\n")
    #     f.write(f"Train file: {TRAIN_FILE}\n")
    #     f.write(f"Eval file: {EVAL_FILE}\n")
    #     f.write(f"Output dir: {OUTPUT_DIR}\n")
    #     f.write(f"Max length: {MAX_LENGTH}\n")
    #     f.write("=" * 80 + "\n\n")

    #     f.write("SUMMARY METRICS\n")
    #     f.write("=" * 80 + "\n")
    #     for k, v in metrics.items():
    #         if k.startswith("eval_"):
    #             f.write(f"{k}: {v}\n")
    #     f.write("\n")

    #     f.write("PER-EXAMPLE RESULTS\n")
    #     f.write("=" * 80 + "\n")

    #     for i in range(len(raw_eval)):
    #         text = raw_eval[i]["text"]
    #         gold_label = ID2LABEL[int(gold_ids[i])]
    #         pred_label = ID2LABEL[int(pred_ids[i])]
    #         correct = pred_label == gold_label

    #         f.write("-" * 80 + "\n")
    #         f.write(f"Example {i}\n")
    #         f.write(f"CORRECT: {'YES' if correct else 'NO'}\n")
    #         f.write(f"GOLD: {gold_label}\n")
    #         f.write(f"PRED: {pred_label}\n\n")
    #         f.write("TEXT:\n")
    #         f.write(text + "\n\n")

    # print(f"Saved model to: {OUTPUT_DIR}")
    # print(f"Saved eval report to: {report_path}")


if __name__ == "__main__":
    main()