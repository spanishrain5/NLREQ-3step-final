from datetime import datetime, date
import os
import json
import gc
import shutil
import random
import csv
from pathlib import Path

import numpy as np
import torch
import evaluate

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    EarlyStoppingCallback,
    set_seed,
)
from peft import LoraConfig, TaskType, get_peft_model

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
            "generation_num_beams": params.get("generation_num_beams"),
            "lora_r": params.get("lora_r"),
            "lora_alpha": params.get("lora_alpha"),
            "lora_dropout": params.get("lora_dropout"),
            "eval_rougeL": metrics.get("eval_rougeL"),
            "eval_exact_match": metrics.get("eval_exact_match"),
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
        "generation_num_beams",
        "lora_r",
        "lora_alpha",
        "lora_dropout",
        "eval_rougeL",
        "eval_exact_match",
        "error",
        "trial_dir",
    ]

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

PROJECT_ROOT = Path("/home/user2/NLREQ")
MODEL_NAME = "google/flan-t5-base"
TRAIN_FILE = str(PROJECT_ROOT / "data/processed/step2_rewrite_v2data/train.jsonl")
EVAL_FILE = str(PROJECT_ROOT / "data/processed/step2_rewrite_v2data/eval.jsonl")

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
BASE_OUTPUT_DIR = PROJECT_ROOT / "src" / "hyperparam_optimization" / f"step2_rewrite_bayesopt_{timestamp}"
BASE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_INPUT_LENGTH = 512
MAX_TARGET_LENGTH = 256

SEED = 42
set_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

raw_datasets = load_dataset("json", data_files={"train": TRAIN_FILE, "eval": EVAL_FILE})

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.padding_side = "right"


def preprocess_function(batch):
    model_inputs = tokenizer(
        batch["input_text"],
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
        padding=False,
    )
    labels = tokenizer(
        text_target=batch["target_text"],
        max_length=MAX_TARGET_LENGTH,
        truncation=True,
        padding=False,
    )
    labels_ids = labels["input_ids"]
    labels_ids = [
        [(t if t != tokenizer.pad_token_id else -100) for t in seq]
        for seq in labels_ids
    ]
    model_inputs["labels"] = labels_ids
    return model_inputs


processed_datasets = raw_datasets.map(
    preprocess_function,
    batched=True,
    remove_columns=raw_datasets["train"].column_names,
)

train_dataset = processed_datasets["train"]
eval_dataset = processed_datasets["eval"]

rouge = evaluate.load("rouge")


def build_compute_metrics(tokenizer):
    def compute_metrics(eval_pred):
        preds, labels = eval_pred

        if isinstance(preds, tuple):
            preds = preds[0]

        preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        decoded_preds = [p.strip() for p in decoded_preds]
        decoded_labels = [l.strip() for l in decoded_labels]

        rouge_res = rouge.compute(predictions=decoded_preds, references=decoded_labels)
        exact_match = np.mean([p == l for p, l in zip(decoded_preds, decoded_labels)])

        return {
            "rougeL": float(rouge_res["rougeL"]),
            "exact_match": float(exact_match),
        }

    return compute_metrics


# batch_configs = [
#     (2, 8),  # effective batch 16
#     (4, 4),  # effective batch 16
#     (2, 4),  # effective batch 8
# ]

batch_config_map = {
    # "bs2_ga8": {"per_device_train_batch_size": 2, "gradient_accumulation_steps": 8},  # effective batch 16
    # "bs4_ga4": {"per_device_train_batch_size": 4, "gradient_accumulation_steps": 4},  # effective batch 16
    "bs2_ga4": {"per_device_train_batch_size": 2, "gradient_accumulation_steps": 4},  # effective batch 8
}

# space = [
#     Real(7e-5, 2e-4, prior="log-uniform", name="learning_rate"),
#     Integer(6, 10, name="num_train_epochs"),
#     Categorical(list(batch_config_map.keys()), name="batch_config"),
#     Real(0.03, 0.08, name="warmup_ratio"),
#     Real(0.0, 0.03, name="weight_decay"),
#     Categorical([4], name="generation_num_beams"),
#     Categorical([32, 64], name="lora_r"),
#     Real(0.0, 0.15, name="lora_dropout"),
# ]

space = [
    Real(1.2e-4, 2.2e-4, prior="log-uniform", name="learning_rate"),
    Integer(16, 22, name="num_train_epochs"),
    Categorical(list(batch_config_map.keys()), name="batch_config"),
    Categorical([0.03], name="warmup_ratio"),
    Categorical([0.028], name="weight_decay"),
    Categorical([4], name="generation_num_beams"),
    Categorical([64], name="lora_r"),
    Categorical([0.128], name="lora_dropout"),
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
    generation_num_beams,
    lora_r,
    lora_dropout,
):
    # per_device_train_batch_size, gradient_accumulation_steps = batch_config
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
        "generation_num_beams": generation_num_beams,
        "lora_r": lora_r,
        "lora_alpha": lora_r,
        "lora_dropout": lora_dropout,
    })

    print("\n" + "=" * 80)
    print(f"TRIAL {trial_num}")
    print(trial_params_for_print)
    print("=" * 80)

    cleanup()

    trainer = None
    model = None
    base_model = None

    try:
        base_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        base_model.config.use_cache = False

        lora_config = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            r=int(lora_r),
            lora_alpha=int(lora_r),
            lora_dropout=float(lora_dropout),
            target_modules=["q", "k", "v", "o"],
            bias="none",
        )

        model = get_peft_model(base_model, lora_config)

        data_collator = DataCollatorForSeq2Seq(tokenizer, model=base_model)

        training_args = Seq2SeqTrainingArguments(
            output_dir=str(trial_dir),
            eval_strategy="steps",
            save_strategy="no",
            eval_steps=100,
            logging_steps=50,
            save_total_limit=1,
            num_train_epochs=int(num_train_epochs),
            per_device_train_batch_size=int(per_device_train_batch_size),
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=int(gradient_accumulation_steps),
            learning_rate=float(learning_rate),
            warmup_ratio=float(warmup_ratio),
            weight_decay=float(weight_decay),
            predict_with_generate=True,
            fp16=False,
            bf16=True,
            tf32=True,
            max_grad_norm=1.0,
            report_to=[],
            # load_best_model_at_end=True,
            metric_for_best_model="rougeL",
            greater_is_better=True,
            generation_max_length=256,
            generation_num_beams=int(generation_num_beams),
            seed=SEED,
            data_seed=SEED,
        )

        trainer = Seq2SeqTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            processing_class=tokenizer,
            compute_metrics=build_compute_metrics(tokenizer),
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        )

        trainer.train()
        eval_metrics = trainer.evaluate()

        rougeL = float(eval_metrics.get("eval_rougeL", 0.0))
        exact_match = float(eval_metrics.get("eval_exact_match", 0.0))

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
                "generation_num_beams": generation_num_beams,
                "lora_r": lora_r,
                "lora_alpha": lora_r,
                "lora_dropout": lora_dropout,
            },
            "metrics": {
                "eval_rougeL": rougeL,
                "eval_exact_match": exact_match,
            },
            "trial_dir": trial_dir,
        })
        trial_history.append(result_row)

        with open(BASE_OUTPUT_DIR / "trial_history.json", "w", encoding="utf-8") as f:
            json.dump(to_jsonable(trial_history), f, indent=2, ensure_ascii=False)

        write_trial_history_csv(
            trial_history,
            BASE_OUTPUT_DIR / "trial_history.csv"
        )

        print(
            f"TRIAL {trial_num} RESULT: "
            f"eval_rougeL={rougeL:.6f}, eval_exact_match={exact_match:.6f}"
        )

        return -rougeL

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
                "generation_num_beams": generation_num_beams,
                "lora_r": lora_r,
                "lora_alpha": lora_r,
                "lora_dropout": lora_dropout,
            },
            "error": str(e),
            "trial_dir": trial_dir,
        })
        trial_history.append(failed_row)

        with open(BASE_OUTPUT_DIR / "trial_history.json", "w", encoding="utf-8") as f:
            json.dump(to_jsonable(trial_history), f, indent=2, ensure_ascii=False)

        write_trial_history_csv(
            trial_history,
            BASE_OUTPUT_DIR / "trial_history.csv"
        )

        cleanup()
        return 1.0

    finally:
        del trainer
        del model
        del base_model
        cleanup()


def main():
    result = gp_minimize(
        func=objective,
        dimensions=space,
        n_calls=30,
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
        "best_eval_rougeL": best_score,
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
                "generation_num_beams",
                "lora_r",
                "lora_dropout",
                "best_eval_rougeL",
            ],
        )
        writer.writeheader()
        writer.writerow(to_jsonable({
            **best_params,
            "best_eval_rougeL": best_score,
        }))

    dump(result, BASE_OUTPUT_DIR / "skopt_result.pkl", store_objective=False)

    print("\nBEST RESULT")
    print(json.dumps(to_jsonable(summary), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()