from datetime import datetime, date
import json
import gc
import random
import csv
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    set_seed,
)
from skopt import gp_minimize, dump
from skopt.space import Real, Integer, Categorical
from skopt.utils import use_named_args

def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()
    return obj


def write_trial_history_csv(trial_history, csv_path):
    rows = []

    for row in trial_history:
        params = row.get("params", {})
        metrics = row.get("metrics", {})

        csv_row = {
            "trial": row.get("trial"),
            "learning_rate": params.get("learning_rate"),
            "num_train_epochs": params.get("num_train_epochs"),
            "batch_config": params.get("batch_config"),
            "per_device_train_batch_size": params.get("per_device_train_batch_size"),
            "gradient_accumulation_steps": params.get("gradient_accumulation_steps"),
            "warmup_ratio": params.get("warmup_ratio"),
            "weight_decay": params.get("weight_decay"),
            "eval_accuracy": metrics.get("eval_accuracy"),
            "eval_macro_precision": metrics.get("eval_macro_precision"),
            "eval_macro_recall": metrics.get("eval_macro_recall"),
            "eval_macro_f1": metrics.get("eval_macro_f1"),
            "eval_requirement_precision": metrics.get("eval_requirement_precision"),
            "eval_requirement_recall": metrics.get("eval_requirement_recall"),
            "eval_requirement_f1": metrics.get("eval_requirement_f1"),
            "eval_not_requirement_precision": metrics.get("eval_not_requirement_precision"),
            "eval_not_requirement_recall": metrics.get("eval_not_requirement_recall"),
            "eval_not_requirement_f1": metrics.get("eval_not_requirement_f1"),
            "error": row.get("error"),
            "trial_dir": row.get("trial_dir"),
        }
        rows.append(to_jsonable(csv_row))

    fieldnames = [
        "trial",
        "learning_rate",
        "num_train_epochs",
        "batch_config",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "warmup_ratio",
        "weight_decay",
        "eval_accuracy",
        "eval_macro_precision",
        "eval_macro_recall",
        "eval_macro_f1",
        "eval_requirement_precision",
        "eval_requirement_recall",
        "eval_requirement_f1",
        "eval_not_requirement_precision",
        "eval_not_requirement_recall",
        "eval_not_requirement_f1",
        "error",
        "trial_dir",
    ]

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


PROJECT_ROOT = Path("/home/user2/NLREQ")
MODEL_NAME = "microsoft/deberta-v3-small"
TRAIN_FILE = str(PROJECT_ROOT / "data/processed/step1_candidate_cls_v3data/train.jsonl")
EVAL_FILE = str(PROJECT_ROOT / "data/processed/step1_candidate_cls_v3data/eval.jsonl")

OUTPUT_NAME = "step1_candidate_cls_bayesopt"

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
BASE_OUTPUT_DIR = PROJECT_ROOT / "src" / "hyperparam_optimization" / f"{OUTPUT_NAME}_{timestamp}"
BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_LENGTH = 384
SEED = 42
LABEL2ID = {"not_requirement": 0, "requirement": 1}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

set_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision("high")


raw_datasets = load_dataset("json", data_files={"train": TRAIN_FILE, "eval": EVAL_FILE})
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

def preprocess_function(batch: Dict[str, Any]) -> Dict[str, Any]:
    enc = tokenizer(
        batch["text"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,
    )
    enc["labels"] = [LABEL2ID[x] for x in batch["label"]]
    return enc


processed_datasets = raw_datasets.map(
    preprocess_function,
    batched=True,
    remove_columns=raw_datasets["train"].column_names,
)

train_dataset = processed_datasets["train"]
eval_dataset = processed_datasets["eval"]
data_collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)


def compute_metrics(eval_pred):
    logits, labels = eval_pred

    if isinstance(logits, tuple):
        logits = logits[0]

    preds = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, preds)

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        labels,
        preds,
        average="macro",
        zero_division=0,
    )

    per_p, per_r, per_f1, _ = precision_recall_fscore_support(
        labels,
        preds,
        labels=[1, 0],
        average=None,
        zero_division=0,
    )

    cm = confusion_matrix(labels, preds, labels=[1, 0])
    tp_requirement = int(cm[0, 0])
    fn_requirement = int(cm[0, 1])
    fp_requirement = int(cm[1, 0])
    tn_not_requirement = int(cm[1, 1])

    return {
        "accuracy": float(acc),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "requirement_precision": float(per_p[0]),
        "requirement_recall": float(per_r[0]),
        "requirement_f1": float(per_f1[0]),
        "not_requirement_precision": float(per_p[1]),
        "not_requirement_recall": float(per_r[1]),
        "not_requirement_f1": float(per_f1[1]),
        "tp_requirement": tp_requirement,
        "tn_not_requirement": tn_not_requirement,
        "fp_requirement": fp_requirement,
        "fn_requirement": fn_requirement,
    }


batch_config_map = {
    # "bs8_ga1": {"per_device_train_batch_size": 8, "gradient_accumulation_steps": 1},
    "bs16_ga1": {"per_device_train_batch_size": 16, "gradient_accumulation_steps": 1},
    # "bs16_ga2": {"per_device_train_batch_size": 16, "gradient_accumulation_steps": 2},
    # "bs8_ga2": {"per_device_train_batch_size": 8, "gradient_accumulation_steps": 2},
}

space = [
    Real(1e-5, 1.6e-5, prior="log-uniform", name="learning_rate"),
    Integer(7, 12, name="num_train_epochs"),
    Categorical(list(batch_config_map.keys()), name="batch_config"),
    Real(0.20, 0.28, name="warmup_ratio"),
    Real(0.001, 0.006, name="weight_decay"),
]

trial_history = []


def cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@use_named_args(space)
def objective(
    learning_rate,
    num_train_epochs,
    batch_config,
    warmup_ratio,
    weight_decay,
):
    cfg = batch_config_map[batch_config]
    per_device_train_batch_size = cfg["per_device_train_batch_size"]
    gradient_accumulation_steps = cfg["gradient_accumulation_steps"]

    trial_num = len(trial_history) + 1
    trial_dir = BASE_OUTPUT_DIR / f"trial_{trial_num:03d}"

    trial_params_for_print = to_jsonable({
        "learning_rate": learning_rate,
        "num_train_epochs": num_train_epochs,
        "batch_config": batch_config,
        "per_device_train_batch_size": per_device_train_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "warmup_ratio": warmup_ratio,
        "weight_decay": weight_decay,
    })

    print("\n" + "=" * 80)
    print(f"TRIAL {trial_num}")
    print(trial_params_for_print)
    print("=" * 80)

    cleanup()

    trainer = None
    model = None

    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME,
            num_labels=2,
            id2label=ID2LABEL,
            label2id=LABEL2ID,
            torch_dtype=torch.float32,
        )

        training_args = TrainingArguments(
            output_dir=str(trial_dir),
            eval_strategy="epoch",
            save_strategy="no",
            logging_strategy="epoch",
            save_total_limit=1,
            num_train_epochs=int(num_train_epochs),
            per_device_train_batch_size=int(per_device_train_batch_size),
            per_device_eval_batch_size=16,
            gradient_accumulation_steps=int(gradient_accumulation_steps),
            learning_rate=float(learning_rate),
            warmup_ratio=float(warmup_ratio),
            weight_decay=float(weight_decay),
            max_grad_norm=1.0,
            fp16=False,
            bf16=True,
            tf32=True,
            report_to=[],
            load_best_model_at_end=False,
            metric_for_best_model="macro_f1",
            greater_is_better=True,
            seed=SEED,
            data_seed=SEED,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        )

        trainer.train()
        eval_metrics = trainer.evaluate()

        macro_f1 = float(eval_metrics.get("eval_macro_f1", 0.0))

        result_row = to_jsonable({
            "trial": trial_num,
            "params": {
                "learning_rate": learning_rate,
                "num_train_epochs": num_train_epochs,
                "batch_config": batch_config,
                "per_device_train_batch_size": per_device_train_batch_size,
                "gradient_accumulation_steps": gradient_accumulation_steps,
                "warmup_ratio": warmup_ratio,
                "weight_decay": weight_decay,
            },
            "metrics": eval_metrics,
            "trial_dir": trial_dir,
        })
        trial_history.append(result_row)

        with open(BASE_OUTPUT_DIR / "trial_history.json", "w", encoding="utf-8") as f:
            json.dump(to_jsonable(trial_history), f, indent=2, ensure_ascii=False)

        write_trial_history_csv(trial_history, BASE_OUTPUT_DIR / "trial_history.csv")

        print(
            f"TRIAL {trial_num} RESULT: "
            f"eval_macro_f1={macro_f1:.6f}, "
            f"eval_requirement_f1={float(eval_metrics.get('eval_requirement_f1', 0.0)):.6f}, "
            f"eval_requirement_recall={float(eval_metrics.get('eval_requirement_recall', 0.0)):.6f}"
        )

        return -macro_f1

    except RuntimeError as e:
        print(f"TRIAL {trial_num} FAILED: {e}")

        failed_row = to_jsonable({
            "trial": trial_num,
            "params": {
                "learning_rate": learning_rate,
                "num_train_epochs": num_train_epochs,
                "batch_config": batch_config,
                "per_device_train_batch_size": per_device_train_batch_size,
                "gradient_accumulation_steps": gradient_accumulation_steps,
                "warmup_ratio": warmup_ratio,
                "weight_decay": weight_decay,
            },
            "error": str(e),
            "trial_dir": trial_dir,
        })
        trial_history.append(failed_row)

        with open(BASE_OUTPUT_DIR / "trial_history.json", "w", encoding="utf-8") as f:
            json.dump(to_jsonable(trial_history), f, indent=2, ensure_ascii=False)

        write_trial_history_csv(trial_history, BASE_OUTPUT_DIR / "trial_history.csv")

        cleanup()
        return 1.0

    finally:
        del trainer
        del model
        cleanup()


def main():
    result = gp_minimize(
        func=objective,
        dimensions=space,
        n_calls=50,
        n_initial_points=6,
        random_state=SEED,
        acq_func="EI",
    )

    best_params = to_jsonable({
        dim.name: val for dim, val in zip(space, result.x)
    })
    best_score = float(-result.fun)

    summary = to_jsonable({
        "best_params": best_params,
        "best_eval_macro_f1": best_score,
        "x_iters": result.x_iters,
        "func_vals": result.func_vals,
    })

    with open(BASE_OUTPUT_DIR / "best_result.json", "w", encoding="utf-8") as f:
        json.dump(to_jsonable(summary), f, indent=2, ensure_ascii=False)

    with open(BASE_OUTPUT_DIR / "best_result.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "learning_rate",
                "num_train_epochs",
                "batch_config",
                "warmup_ratio",
                "weight_decay",
                "best_eval_macro_f1",
            ],
        )
        writer.writeheader()
        writer.writerow(to_jsonable({
            **best_params,
            "best_eval_macro_f1": best_score,
        }))

    dump(result, BASE_OUTPUT_DIR / "skopt_result.pkl", store_objective=False)

    print("\nBEST RESULT")
    print(json.dumps(to_jsonable(summary), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
