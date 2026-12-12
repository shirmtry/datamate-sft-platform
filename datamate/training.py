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
    """Run a real smoke test before TRAIN-only QLoRA; retain every checkpoint."""
    from .gates import training_gate
    training_gate(dataset_root, config["authorization_path"])
    from pathlib import Path
    import gc
    import json
    import math
    import time
    import datetime as dt
    import torch
    import numpy as np
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              Trainer, TrainerCallback, TrainingArguments, set_seed)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict
    from .context import read_jsonl, write_json, build_messages
    from .sandbox import Sandbox
    from .inference import solve
    from .answers import exact_match
    from .provenance import canonical, file_sha, sha
    from .model_artifacts import restore_experiment

    root, work = Path(dataset_root), Path(work)
    work.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    identity = {"experiment_id": config["experiment_id"], "source_sha": config["source_commit"],
                "artifact_sha": file_sha(root / "artifact_hashes.json"),
                "sft_manifest_sha256": file_sha(root / "train_manifest.json"),
                "model_revision": config["model_revision"], "config": config}
    identity_path = work / "experiment_identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text(encoding="utf-8")) != identity:
        raise RuntimeError("Experiment output already belongs to a different source/configuration")
    write_json(identity_path, identity)
    set_seed(config["seed"])
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU assigned; refusing CPU 7B training")
    environment = {"torch": torch.__version__, "cuda": torch.version.cuda,
                   "devices": [{"name":torch.cuda.get_device_name(i),
                                "total_memory_bytes":torch.cuda.get_device_properties(i).total_memory}
                               for i in range(torch.cuda.device_count())]}
    write_json(work / "environment.json", environment)
    status("loading_model", **environment)
    tokenizer = AutoTokenizer.from_pretrained(config["model_id"], revision=config["model_revision"], trust_remote_code=False)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.padding_side = "right"
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                      bnb_4bit_compute_dtype=torch.float16)
    device_map = "balanced" if torch.cuda.device_count() > 1 else {"": 0}
    model = AutoModelForCausalLM.from_pretrained(config["model_id"], revision=config["model_revision"], trust_remote_code=False, quantization_config=quantization,
                    torch_dtype=torch.float16, device_map=device_map, attn_implementation="sdpa",
                    max_memory={i:int(torch.cuda.get_device_properties(i).total_memory*.85) for i in range(torch.cuda.device_count())})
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
    collator = CompletionCollator(tokenizer)
    input_device = model.get_input_embeddings().weight.device
    # All examples have already passed token/provenance validation. Exercise both
    # the smallest and longest real training examples before the controlled run.
    selected = sorted({min(range(len(train_data)),key=lambda i:len(train_data[i]["input_ids"])),
                       max(range(len(train_data)),key=lambda i:len(train_data[i]["input_ids"]))})
    smoke_dir = work / "smoke_checkpoint"
    if smoke_dir.exists():
        raise RuntimeError("Preserve existing smoke checkpoint; use an explicit experiment resume")
    smoke_losses = []
    model.train()
    smoke_optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=config["learning_rate"])
    for index in selected:
        batch = {k:v.to(input_device) for k,v in collator([train_data[index]]).items()}
        loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite smoke forward loss")
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        if not gradients or not all(torch.isfinite(g).all().item() for g in gradients):
            raise RuntimeError("Missing or nonfinite smoke backward gradients")
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],.3)
        smoke_optimizer.step(); smoke_optimizer.zero_grad(set_to_none=True)
        smoke_losses.append({"id":train_rows[index]["id"],"tokens":len(train_data[index]["input_ids"]),"loss":float(loss.detach())})
        status("smoke_step", **smoke_losses[-1])
        del batch,loss,gradients
    model.save_pretrained(smoke_dir,safe_serialization=True)
    tokenizer.save_pretrained(smoke_dir)
    model.eval()
    probe = {k:v.to(input_device) for k,v in collator([train_data[selected[0]]]).items()}
    with torch.no_grad(): before_reload = float(model(**probe).loss)
    state = load_peft_weights(str(smoke_dir),device="cpu")
    if not state: raise RuntimeError("Smoke checkpoint contains no adapter weights")
    # Prove load restores weights after an intentional in-memory perturbation.
    with torch.no_grad():
        parameter = next(p for p in model.parameters() if p.requires_grad)
        parameter.add_(1)
    set_peft_model_state_dict(model,state,adapter_name="default")
    with torch.no_grad(): after_reload = float(model(**probe).loss)
    if not math.isfinite(after_reload) or not math.isclose(before_reload,after_reload,rel_tol=1e-4,abs_tol=1e-4):
        raise RuntimeError("Smoke checkpoint reload changed its forward loss")
    smoke_hashes = {p.relative_to(smoke_dir).as_posix():file_sha(p) for p in smoke_dir.rglob("*") if p.is_file()}
    smoke = {"status":"PASSED","forward_backward":True,"finite_loss":True,"steps":smoke_losses,
             "checkpoint_save_reload":True,"before_reload_loss":before_reload,"after_reload_loss":after_reload,
             "checkpoint_files":smoke_hashes,"checkpoint_sha256":sha(canonical(smoke_hashes)),
             "input_isolation":"PASSED","test_files_accessible":False}
    write_json(work / "smoke_test.json",smoke);status("smoke_complete",**smoke)
    del smoke_optimizer,state,probe
    gc.collect();torch.cuda.empty_cache()
    # Smoke updates are documented as a short warmup; subsequent baseline starts
    # from this verified adapter and uses a fresh optimizer over all 1,078 records.
    model.train()

    class ProgressCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if any(isinstance(v,(int,float)) and not math.isfinite(v) for v in (logs or {}).values()):
                raise RuntimeError("Nonfinite training metric; preserving checkpoints and stopping")
            status("training", step=state.global_step, max_steps=state.max_steps, **(logs or {}))
        def on_save(self, args, state, control, **kwargs):
            checkpoint=Path(args.output_dir) / f"checkpoint-{state.global_step}"
            write_json(checkpoint/"experiment_identity.json",identity)
            hashes={p.relative_to(checkpoint).as_posix():file_sha(p) for p in checkpoint.rglob("*") if p.is_file()}
            write_json(work / f"checkpoint_{state.global_step}_hashes.json",hashes)
            status("checkpoint_saved", step=state.global_step, checkpoint=str(checkpoint),sha256=sha(canonical(hashes)))

    class ExactMatchTrainer(Trainer):
        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            metrics = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
            self.model.eval()
            if not math.isfinite(metrics[metric_key_prefix+"_loss"]):
                raise RuntimeError("Nonfinite development loss")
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
        save_total_limit=None, load_best_model_at_end=True, metric_for_best_model="exact_match", greater_is_better=True,
        report_to="none", seed=config["seed"], data_seed=config["seed"], dataloader_num_workers=0,
        remove_unused_columns=False, warmup_ratio=.03, lr_scheduler_type="cosine", max_grad_norm=.3,
        prediction_loss_only=True, eval_accumulation_steps=1)
    # One process owns the sharded quantized model. Trainer must not wrap it in
    # DataParallel, which would replicate a model already split across two T4s.
    if torch.cuda.device_count()>1: arguments._n_gpu=1
    trainer = ExactMatchTrainer(model=model, args=arguments, train_dataset=train_data, eval_dataset=val_data,
                               data_collator=collator, callbacks=[ProgressCallback()])
    from transformers.trainer_utils import get_last_checkpoint
    resume = get_last_checkpoint(str(work / "checkpoints")) if (work / "checkpoints").exists() else None
    if resume: restore_experiment(resume,identity["source_sha"],identity["artifact_sha"])
    status("training", resume_from=resume)
    result = trainer.train(resume_from_checkpoint=resume)
    best_step = int(Path(trainer.state.best_model_checkpoint).name.rsplit("-",1)[-1]) if trainer.state.best_model_checkpoint else None
    saved_evaluation=work/f"validation_step_{best_step}.json"
    final_metrics = (json.loads(saved_evaluation.read_text(encoding="utf-8"))["metrics"]
                     if saved_evaluation.exists() else trainer.evaluate())
    adapter = work / ("best_adapter_step_"+str(trainer.state.global_step))
    if adapter.exists(): raise RuntimeError("Refusing to overwrite a preserved adapter")
    model.save_pretrained(adapter, safe_serialization=True)
    tokenizer.save_pretrained(adapter)
    write_json(work / "training_metrics.json", {"train": result.metrics, "validation": final_metrics,
              "best_checkpoint": trainer.state.best_model_checkpoint, "adapter": str(adapter), "config": config,
              "runtime_seconds":time.monotonic()-started,"environment":environment,"identity":identity,
              "completed_utc":dt.datetime.now(dt.timezone.utc).isoformat()})
    hashes={p.relative_to(adapter).as_posix():file_sha(p) for p in adapter.rglob("*") if p.is_file()}
    write_json(work / "model_candidate_manifest.json",{"status":"PASSED","adapter_root":str(adapter),
              "adapter_files":hashes,"model_sha256":sha(canonical(hashes)),"base_model":config["model_id"],
              "base_revision":config["model_revision"],"experiment_id":config["experiment_id"],
              "source_commit":config["source_commit"],"sft_manifest_sha256":identity["sft_manifest_sha256"]})
    model.eval()
    model.config.use_cache = True
    status("training_complete", checkpoint=str(adapter), validation_exact_match=final_metrics.get("eval_exact_match"))
    return model, tokenizer
