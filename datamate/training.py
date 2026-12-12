from __future__ import annotations

import random


def encode_record(tokenizer, row, max_length):
    prompt = tokenizer.apply_chat_template(row["messages"][:-1], tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
    tokens = tokenizer(full, add_special_tokens=False)["input_ids"]
    prefix = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if tokens[:len(prefix)] != prefix:
        raise ValueError("Tokenizer prompt prefix is not identical to SFT prefix")
    if len(tokens) > max_length:
        raise ValueError(f"Record {row['id']} requires {len(tokens)} tokens, limit={max_length}; no silent truncation")
    if len(prefix) >= len(tokens):
        raise ValueError("No assistant completion tokens")
    return {"input_ids": tokens, "attention_mask": [1] * len(tokens),
            "labels": [-100] * len(prefix) + tokens[len(prefix):]}


class CompletionCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, examples):
        import torch
        width = max(len(row["input_ids"]) for row in examples)
        width = ((width + 7) // 8) * 8
        batches = {"input_ids": [], "attention_mask": [], "labels": []}
        for row in examples:
            count = width - len(row["input_ids"])
            batches["input_ids"].append(row["input_ids"] + [self.tokenizer.pad_token_id] * count)
            batches["attention_mask"].append(row["attention_mask"] + [0] * count)
            batches["labels"].append(row["labels"] + [-100] * count)
        return {name: torch.tensor(value, dtype=torch.long) for name, value in batches.items()}


class Generator:
    def __init__(self, model, tokenizer, max_tokens=768, max_input_tokens=24000):
        self.model, self.tokenizer, self.max_tokens, self.max_input_tokens = model, tokenizer, max_tokens, max_input_tokens

    def __call__(self, messages):
        import torch
        tokens = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt")
        if tokens.shape[1] > self.max_input_tokens:
            raise ValueError(f"Input {tokens.shape[1]} exceeds inference token budget {self.max_input_tokens}")
        tokens = tokens.to(self.model.get_input_embeddings().weight.device)
        with torch.inference_mode():
            output = self.model.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                      max_new_tokens=self.max_tokens, do_sample=False, use_cache=True,
                      pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(output[0, tokens.shape[1]:], skip_special_tokens=True)


def train(config, dataset_root, work, status):
    from .gates import training_gate
    training_gate(dataset_root, config["authorization_path"])
    from pathlib import Path
    import json
    import torch
    import numpy as np
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              Trainer, TrainerCallback, TrainingArguments, set_seed)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from .context import read_jsonl, write_json, build_messages
    from .sandbox import Sandbox
    from .inference import solve
    from .answers import exact_match

    root, work = Path(dataset_root), Path(work)
    set_seed(config["seed"])
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU assigned; refusing CPU 7B training")
    status("loading_model", gpu=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    tokenizer = AutoTokenizer.from_pretrained(config["model_id"], revision=config["model_revision"], trust_remote_code=False)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "right"
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                      bnb_4bit_compute_dtype=torch.float16)
    device_map = "balanced" if torch.cuda.device_count() > 1 else {"": 0}
    model = AutoModelForCausalLM.from_pretrained(config["model_id"], revision=config["model_revision"], trust_remote_code=False, quantization_config=quantization,
                    torch_dtype=torch.float16, device_map=device_map, attn_implementation="sdpa")
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=config["lora_r"], lora_alpha=config["lora_alpha"],
                 lora_dropout=config["lora_dropout"], target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                 bias="none", task_type="CAUSAL_LM"))
    train_rows, val_rows = read_jsonl(root / "train_sft.jsonl"), read_jsonl(root / "development_sft.jsonl")
    train_data = [encode_record(tokenizer, row, config["max_sequence_length"]) for row in train_rows]
    val_data = [encode_record(tokenizer, row, config["max_sequence_length"]) for row in val_rows]
    total_tokens = sum(len(r["input_ids"]) for r in train_data)
    status("training_ready", train_records=len(train_data), validation_records=len(val_data), train_tokens=total_tokens)

    class ProgressCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            status("training", step=state.global_step, max_steps=state.max_steps, **(logs or {}))
        def on_save(self, args, state, control, **kwargs):
            status("checkpoint_saved", step=state.global_step, checkpoint=str(Path(args.output_dir) / f"checkpoint-{state.global_step}"))

    class ExactMatchTrainer(Trainer):
        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            metrics = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
            self.model.eval()
            generator = Generator(self.model, tokenizer, config["max_new_tokens"], config["max_sequence_length"] + 3000)
            correct, errors, results = 0, 0, []
            for row in val_rows:
                q = {"id": row["id"], "business_id": row["business_id"], "as_of_date": row["as_of_date"], "question": row["question"]}
                with Sandbox(root / "cache", "train", row["business_id"], timeout=25) as sandbox:
                    prediction, attempts = solve(q, row["messages"][:-1], generator, sandbox, max_repairs=0)
                matched = exact_match(prediction, row["expected"])
                correct += matched
                errors += prediction["type"] == "abstain"
                results.append({"id": row["id"], "prediction": prediction, "correct": matched, "attempts": attempts})
                status("validation", step=self.state.global_step, progress=len(results), total=len(val_rows), correct=correct)
            metrics[metric_key_prefix + "_exact_match"] = correct / len(val_rows)
            write_json(work / f"validation_step_{self.state.global_step}.json", {"metrics": metrics, "results": results, "unresolved": errors})
            self.log({metric_key_prefix + "_exact_match": metrics[metric_key_prefix + "_exact_match"]})
            self.model.train()
            return metrics

    arguments = TrainingArguments(output_dir=str(work / "checkpoints"), num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["micro_batch_size"], per_device_eval_batch_size=1,
        gradient_accumulation_steps=config["gradient_accumulation_steps"], learning_rate=config["learning_rate"],
        fp16=True, gradient_checkpointing=True, optim="paged_adamw_8bit", logging_steps=1,
        eval_strategy="steps", save_strategy="steps", eval_steps=config["eval_steps"], save_steps=config["eval_steps"],
        save_total_limit=2, load_best_model_at_end=True, metric_for_best_model="exact_match", greater_is_better=True,
        report_to="none", seed=config["seed"], data_seed=config["seed"], dataloader_num_workers=0,
        remove_unused_columns=False, warmup_ratio=.03, lr_scheduler_type="cosine", max_grad_norm=.3,
        prediction_loss_only=True, eval_accumulation_steps=1)
    trainer = ExactMatchTrainer(model=model, args=arguments, train_dataset=train_data, eval_dataset=val_data,
                               data_collator=CompletionCollator(tokenizer), callbacks=[ProgressCallback()])
    from transformers.trainer_utils import get_last_checkpoint
    resume = get_last_checkpoint(str(work / "checkpoints")) if (work / "checkpoints").exists() else None
    status("training", resume_from=resume)
    result = trainer.train(resume_from_checkpoint=resume)
    final_metrics = trainer.evaluate()
    adapter = work / "best_adapter"
    model.save_pretrained(adapter, safe_serialization=True)
    tokenizer.save_pretrained(adapter)
    write_json(work / "training_metrics.json", {"train": result.metrics, "validation": final_metrics,
              "best_checkpoint": trainer.state.best_model_checkpoint, "adapter": str(adapter), "config": config})
    model.eval()
    model.config.use_cache = True
    status("training_complete", checkpoint=str(adapter), validation_exact_match=final_metrics.get("eval_exact_match"))
    return model, tokenizer
