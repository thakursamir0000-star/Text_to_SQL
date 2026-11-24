from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import yaml

from t2sql.data import read_jsonl
from t2sql.prompts import render_training_text
from t2sql.repro import file_sha256, runtime_metadata
from t2sql.schema import schema_from_database, trim_schema


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for the portfolio split")
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--databases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    import numpy as np
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )
    from transformers.trainer_utils import get_last_checkpoint

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(
        config["model_name"], revision=config.get("model_revision")
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def formatted_rows(path: Path, limit: int | None = None) -> list[dict[str, str]]:
        examples = read_jsonl(path)
        if limit is not None:
            examples = examples[:limit]
        rows = []
        for example in examples:
            database = args.databases / example.db_id / f"{example.db_id}.sqlite"
            schema = trim_schema(
                schema_from_database(database, 3), int(config["max_schema_chars"])
            )
            prefix, full = render_training_text(tokenizer, schema, example.question, example.query)
            rows.append({"prompt": prefix, "completion": full[len(prefix) :]})
        return rows

    train_rows = formatted_rows(
        args.train, int(config.get("smoke_train_examples", 128)) if args.smoke_test else None
    )
    validation_rows = formatted_rows(
        args.validation,
        int(config.get("smoke_validation_examples", 32)) if args.smoke_test else None,
    )
    train_dataset = Dataset.from_list(train_rows)
    validation_dataset = Dataset.from_list(validation_rows)

    compute_dtype = torch.float16
    quantization_config = config.get("quantization", {})
    load_in_4bit = bool(quantization_config.get("load_in_4bit", False))
    model_kwargs = {
        "revision": config.get("model_revision"),
        "device_map": "auto",
    }
    if load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quantization_config.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_use_double_quant=bool(
                quantization_config.get("bnb_4bit_use_double_quant", True)
            ),
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        model_kwargs["torch_dtype"] = compute_dtype
    model = AutoModelForCausalLM.from_pretrained(config["model_name"], **model_kwargs)
    if load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=bool(config.get("gradient_checkpointing", True)),
        )
    model.config.use_cache = False
    if bool(config.get("gradient_checkpointing", True)):
        # Full-precision LoRA freezes the embedding weights. Gradient
        # checkpointing therefore needs the embedding outputs to require
        # gradients, otherwise the checkpointed graph has no grad_fn.
        model.enable_input_require_grads()
    lora = config["lora"]
    model = get_peft_model(
        model,
        LoraConfig(
            r=int(lora["rank"]),
            lora_alpha=int(lora["alpha"]),
            lora_dropout=float(lora["dropout"]),
            target_modules=lora["target_modules"],
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    class CompletionOnlyCollator:
        def __call__(self, features):
            inputs: list[dict] = []
            labels: list[list[int]] = []
            for item in features:
                prompt_ids = tokenizer(item["prompt"], add_special_tokens=False)["input_ids"]
                completion_ids = tokenizer(
                    item["completion"] + tokenizer.eos_token, add_special_tokens=False
                )["input_ids"]
                max_length = int(config["max_length"])
                completion_ids = completion_ids[: max_length // 2]
                prompt_budget = max_length - len(completion_ids)
                if len(prompt_ids) > prompt_budget:
                    # Keep instructions/schema from the front and the question from
                    # the end while always reserving labels for the SQL completion.
                    head = (prompt_budget * 3) // 4
                    tail = prompt_budget - head
                    prompt_ids = prompt_ids[:head] + prompt_ids[-tail:]
                input_ids = prompt_ids + completion_ids
                row_labels = [-100] * len(prompt_ids) + completion_ids
                if not completion_ids:
                    raise ValueError("SQL completion tokenized to an empty sequence")
                inputs.append(
                    {"input_ids": input_ids, "attention_mask": [1] * len(input_ids)}
                )
                labels.append(row_labels)
            batch = tokenizer.pad(inputs, padding=True, return_tensors="pt")
            width = batch["input_ids"].shape[1]
            batch["labels"] = torch.tensor(
                [row + [-100] * (width - len(row)) for row in labels]
            )
            return batch

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(output),
        num_train_epochs=float(config["epochs"]),
        max_steps=int(config.get("smoke_steps", 50)) if args.smoke_test else -1,
        learning_rate=float(config["learning_rate"]),
        weight_decay=float(config.get("weight_decay", 0.0)),
        # Newer Transformers releases removed warmup_ratio from the
        # TrainingArguments constructor. For this frozen 5,000-example,
        # two-epoch run, 38 optimizer steps is the registered 3% warmup.
        warmup_steps=(
            2
            if args.smoke_test
            else int(config.get("warmup_steps", 38))
        ),
        lr_scheduler_type=config["lr_scheduler_type"],
        per_device_train_batch_size=int(config["per_device_train_batch_size"]),
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=int(config["gradient_accumulation_steps"]),
        gradient_checkpointing=bool(config.get("gradient_checkpointing", True)),
        eval_strategy="steps",
        eval_steps=5 if args.smoke_test else int(config["eval_steps"]),
        save_steps=5 if args.smoke_test else int(config["save_steps"]),
        logging_steps=1 if args.smoke_test else int(config["logging_steps"]),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=True,
        seed=seed,
        report_to="none",
        remove_unused_columns=False,
        save_total_limit=2,
    )
    trainer = Trainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        args=training_args,
        data_collator=CompletionOnlyCollator(),
        callbacks=(
            []
            if args.smoke_test
            else [EarlyStoppingCallback(early_stopping_patience=3)]
        ),
    )
    checkpoint = get_last_checkpoint(str(output)) if args.resume else None
    result = trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model(str(output))
    tokenizer.save_pretrained(str(output))
    history = trainer.state.log_history
    if history:
        fieldnames = sorted({key for row in history for key in row})
        with (output / "training_curve.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(history)
    reproducibility = runtime_metadata(
        seed=seed,
        model_revision=config.get("model_revision"),
        config=config,
        data_files={"train": args.train, "validation": args.validation},
    )
    (output / "training_summary.json").write_text(
        json.dumps({"metrics": result.metrics, "reproducibility": reproducibility}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    weights = next(
        (
            path
            for name in ("adapter_model.safetensors", "adapter_model.bin")
            if (path := output / name).exists()
        ),
        None,
    )
    if weights:
        (output / "adapter.sha256").write_text(
            f"{file_sha256(weights)}  {weights.name}\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
