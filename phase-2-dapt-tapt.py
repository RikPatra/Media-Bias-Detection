"""
Phase 2A: DAPT + TAPT (MLM) script.

Usage:
  - DAPT: train on a large unlabeled corpus (CSV with columns 'id','text').
  - TAPT: train on the task corpus (use the labeled texts produced in Phase1).
You can run DAPT first and then TAPT starting from the DAPT checkpoint.

Examples:
  # DAPT (large unlabeled corpus)
  python3 phase-2-dapt-tapt.py \
    --mode dapt \
    --unlabeled-csv datasets/unlabelled/unlabelled-corpus.csv \
    --text-col text \
    --output-dir outputs/dapt_roberta_base \
    --model-name roberta-base \
    --per-device-train-batch-size 32 \
    --max-steps 12500

  # TAPT (task-adaptive pretraining) using DAPT checkpoint as starting point:
  python phase2_dapt_tapt_mlm.py \
    --mode tapt \
    --unlabeled-csv /path/to/phase1_train_texts.csv \
    --text-col text \
    --output-dir outputs/dapt_roberta_base_tapt \
    --model-name outputs/dapt_roberta_base/checkpoint-last \
    --per-device-train-batch-size 16 \
    --num-epochs 10

Notes & defaults are tuned per Gururangan et al., 2020.
"""

import os
import argparse
import math
from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
    Trainer, TrainingArguments
)
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def make_dataset_from_csv(csv_path, text_col):
    # expects CSV with a text column
    ds = load_dataset("csv", data_files=csv_path, split="train")
    # keep only text col and drop rows with empty text
    ds = ds.map(lambda x: {text_col: x[text_col]})
    ds = ds.filter(lambda x: x[text_col] is not None and x[text_col].strip() != "")
    return ds

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=["dapt","tapt","both"], default="both",
                        help="Run DAPT (large unlabeled), TAPT (task unlabeled), or both sequentially.")
    parser.add_argument("--unlabeled-csv", type=str, required=True,
                        help="Path to unlabeled CSV (for DAPT or TAPT depending on mode). If 'both', supply a CSV that is the big unlabeled corpus and use --task-csv for TAPT.")
    parser.add_argument("--task-csv", type=str, default=None,
                        help="Path to task-specific unlabeled CSV (for TAPT); used if --mode both or --mode tapt.")
    parser.add_argument("--text-col", type=str, default="text", help="Column name containing text.")
    parser.add_argument("--model-name", type=str, default="roberta-base", help="Base model name or checkpoint.")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for checkpoint.")
    # training hyperparams
    parser.add_argument("--per-device-train-batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--max-steps", type=int, default=12500, help="Total optimization steps for DAPT (Gururangan used ~12.5k).")
    parser.add_argument("--num-epochs", type=int, default=100, help="TAPT can use many epochs on small dataset.")
    parser.add_argument("--mlm-prob", type=float, default=0.15)
    parser.add_argument("--save-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # DAPT stage: large unlabeled
    def run_mlm_training(input_csv, model_init, output_dir, is_tapt=False):
        # load dataset
        ds = make_dataset_from_csv(input_csv, args.text_col)
        logger.info(f"Loaded unlabeled dataset from {input_csv} with {len(ds)} rows.")

        # tokenizer & model
        tokenizer = AutoTokenizer.from_pretrained(model_init, use_fast=True)
        model = AutoModelForMaskedLM.from_pretrained(model_init)

        # Preprocessing: tokenize
        def tokenize_function(examples):
            return tokenizer(examples[args.text_col], truncation=True, max_length=512)
        tokenized = ds.map(tokenize_function, batched=True, remove_columns=ds.column_names)

        # data collator
        data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm_probability=args.mlm_prob)

        # training args (different defaults for DAPT vs TAPT)
        if not is_tapt:
            max_steps = args.max_steps
            num_train_epochs = 1
        else:
            max_steps = -1
            num_train_epochs = args.num_epochs

        training_args = TrainingArguments(
            output_dir=output_dir,
            overwrite_output_dir=True,
            do_train=True,
            per_device_train_batch_size=args.per_device_train_batch_size,
            gradient_accumulation_steps=1,
            max_steps=max_steps,
            num_train_epochs=num_train_epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            logging_steps=200,
            save_steps=args.save_steps,
            save_total_limit=5,
            fp16=True if (os.getenv("CUDA_VISIBLE_DEVICES") is not None) else False,
            seed=args.seed,
            dataloader_num_workers=4
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized,
            data_collator=data_collator
        )

        trainer.train()
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        logger.info(f"Saved MLM checkpoint to {output_dir}")

    # run requested mode
    if args.mode in ["dapt", "both"]:
        dapt_out = os.path.join(args.output_dir, "dapt")
        os.makedirs(dapt_out, exist_ok=True)
        run_mlm_training(args.unlabeled_csv, args.model_name, dapt_out, is_tapt=False)
        start_for_tapt = dapt_out
    else:
        start_for_tapt = args.model_name

    if args.mode in ["tapt", "both"]:
        if args.mode == "tapt" and args.task_csv is None:
            raise ValueError("For TAPT mode please supply --task-csv with the task's unlabeled texts.")
        if args.mode == "both" and args.task_csv is None:
            raise ValueError("When running both, provide --task-csv for TAPT.")
        tapt_out = os.path.join(args.output_dir, "tapt")
        os.makedirs(tapt_out, exist_ok=True)
        run_mlm_training(args.task_csv, start_for_tapt, tapt_out, is_tapt=True)

if __name__ == "__main__":
    main()
