import os
import random
from datasets import load_dataset
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    EarlyStoppingCallback
)
from peft import LoraConfig, TaskType, get_peft_model
import numpy as np
import evaluate
import json, re
from collections import Counter
from pathlib import Path
import subprocess
import sys

torch.set_float32_matmul_precision("high")

PROJECT_ROOT = Path("/home/user2/NLREQ")
MODEL_NAME = "google/t5-v1_1-base"
TRAIN_FILE = str(PROJECT_ROOT / "data/processed/step2_rewrite_v2data/train.jsonl")
EVAL_FILE = str(PROJECT_ROOT / "data/processed/step2_rewrite_v2data/eval.jsonl")
OUTPUT_DIR = str(PROJECT_ROOT / "models/step2_rewrite_v1_1")

MAX_INPUT_LENGTH = 512
MAX_TARGET_LENGTH = 256

def main():
    data_files = {"train": TRAIN_FILE, "eval": EVAL_FILE}
    raw_datasets = load_dataset("json", data_files=data_files)

    print("TRAIN_FILE:", TRAIN_FILE)
    print("EVAL_FILE:", EVAL_FILE)
    print("Train size:", len(raw_datasets["train"]))
    print("Eval size:", len(raw_datasets["eval"]))
    print("Train sample[0] target:", raw_datasets["train"][0]["target_text"][:200])
    print("Eval sample[0] target:", raw_datasets["eval"][0]["target_text"][:200])

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.padding_side = "right"

    base_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    base_model.config.use_cache = False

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

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=base_model)


    rouge = evaluate.load("rouge")

    def compute_metrics(eval_pred):
        preds, labels = eval_pred

        if isinstance(preds, tuple):
            print("preds is tuple of len", len(preds))
            preds = preds[0]

        preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
      
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        decoded_preds = [p.strip() for p in decoded_preds]
        decoded_labels = [l.strip() for l in decoded_labels]

        rouge_res = rouge.compute(predictions=decoded_preds, references=decoded_labels)

        exact_match = np.mean([p == l for p, l in zip(decoded_preds, decoded_labels)])

        return {
            "rougeL": rouge_res["rougeL"],
            "exact_match": float(exact_match),
        }
    
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=64,              
        lora_alpha=64,
        lora_dropout=0.128,
        target_modules=["q", "k", "v", "o"],
        bias="none",
    )

    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()  

    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="steps",
        save_strategy="steps",
        logging_strategy="steps",
        eval_steps=75,
        save_steps=75,
        logging_steps=75,
        save_total_limit=1,
        num_train_epochs=17,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1.35e-4,
        warmup_ratio=0.03,
        weight_decay=0.028,
        predict_with_generate=True,
        fp16=False,
        bf16=True,
        tf32=True,
        max_grad_norm=1.0,
        report_to=[],
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        greater_is_better=True,
        generation_max_length=256,
        generation_num_beams=4
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=10)]
    )

    trainer.train()

    print(trainer.state)

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    with open(Path(OUTPUT_DIR) / "log_history.json", "w") as f:
        json.dump(trainer.state.log_history, f)

    pred_output = trainer.predict(eval_dataset)
    
    preds = pred_output.predictions
    labels = pred_output.label_ids
    
    preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
    decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    
    np.savez(
        Path(OUTPUT_DIR) / "generation_outputs.npz",
        preds=decoded_preds,
        labels=decoded_labels
    )
    
    # eval_script = PROJECT_ROOT / "src/step2_rewrite/generation_eval_HF.py"
    # if eval_script.exists():
    #     print(f"Running generation eval: {eval_script}")
    #     result = subprocess.run([sys.executable, str(eval_script)], cwd=str(PROJECT_ROOT))
    #     if result.returncode != 0:
    #         raise RuntimeError(f"Generation eval failed with exit code {result.returncode}")
    # else:
    #     print(f"Generation eval script not found: {eval_script}")

    # model.eval()

    # n_examples = 5

    # num_examples = min(5, len(raw_datasets["eval"])) - first n
    # indices = random.sample(range(len(raw_datasets["eval"])), k=min(n_examples, len(raw_datasets["eval"]))) # random n


if __name__ == "__main__":
    main()
