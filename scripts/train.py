from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import yaml

from t2sql.data import read_jsonl
from t2sql.prompts import make_prompt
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
            rows.append(
                {
                    "prompt": make_prompt(schema, example.question),
                    "completion": example.query,
                }
            )
        return rows

    train_rows = formatted_rows(args.train, 64 if args.smoke_test else None)
    validation_rows = formatted_rows(args.validation, 16 if args.smoke_test else None)
    train_dataset = Dataset.from_list(train_rows)
    validation_dataset = Dataset.from_list(validation_rows)

    compute_dtype = torch.float16
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        config["model_name"], quantization_config=quantization, device_map="auto"
    )
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=bool(config.get("gradient_checkpointing", True))
    )
    model.config.use_cache = False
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
                prompt_ids = tokenizer(item["prompt"], add_special_tokens=True)["input_ids"]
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
        max_steps=10 if args.smoke_test else -1,
        learning_rate=float(config["learning_rate"]),
        lr_scheduler_type=config["lr_scheduler_type"],
        per_device_train_batch_size=int(config["per_device_train_batch_size"]),
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=int(config["gradient_accumulation_steps"]),
        gradient_checkpointing=bool(config.get("gradient_checkpointing", True)),
        evaluation_strategy="steps",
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
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )
    checkpoint = get_last_checkpoint(str(output)) if args.resume else None
    result = trainer.train(resume_from_checkpoint=checkpoint)
    trainer.save_model(str(output))
    tokenizer.save_pretrained(str(output))
    (output / "training_summary.json").write_text(
        json.dumps(result.metrics, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
