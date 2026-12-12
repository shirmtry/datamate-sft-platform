"""Pinned Kaggle runtime preflight followed by smoke and controlled baseline."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--lock",type=Path,required=True)
    lock=json.loads(parser.parse_args().lock.read_text(encoding="utf-8"))
    source=Path(__file__).resolve().parents[1]
    from datamate.provenance import dump_json,file_sha
    from datamate.gates import inspect_inputs,install_test_read_guard
    artifact=Path(lock["artifact_root"])
    if file_sha(artifact/"artifact_hashes.json")!=lock["artifact_hashes_sha256"]:
        raise RuntimeError("Artifact manifest differs from reviewed lock")
    if subprocess.check_output(["git","-C",str(source),"rev-parse","HEAD"],text=True).strip()!=lock["source_commit"]:
        raise RuntimeError("Source checkout differs from reviewed lock")
    validation=inspect_inputs("/kaggle/input",artifact)
    install_test_read_guard()
    import torch
    from transformers import AutoConfig,AutoTokenizer
    from datamate.training import encode_record,train
    from datamate.provenance import load_jsonl
    config=json.loads((source/"kaggle/config.json").read_text(encoding="utf-8"))
    config.update(model_revision=lock["model_revision"],source_commit=lock["source_commit"],
                  experiment_id=lock["authorization"]["experiment_id"])
    if not torch.cuda.is_available():raise RuntimeError("GPU is unavailable")
    devices=[{"name":torch.cuda.get_device_name(i),"memory_bytes":torch.cuda.get_device_properties(i).total_memory,
              "free_memory_bytes":torch.cuda.mem_get_info(i)[0]} for i in range(torch.cuda.device_count())]
    if not devices or min(d["free_memory_bytes"] for d in devices)<10*1024**3:
        raise RuntimeError("Insufficient GPU memory for controlled QLoRA baseline")
    model_config=AutoConfig.from_pretrained(config["model_id"],revision=config["model_revision"],trust_remote_code=False)
    tokenizer=AutoTokenizer.from_pretrained(config["model_id"],revision=config["model_revision"],trust_remote_code=False)
    if model_config.model_type!="qwen2" or tokenizer.vocab_size>model_config.vocab_size:
        raise RuntimeError("Unexpected model/tokenizer compatibility")
    token_counts={}
    for name in ["train","development"]:
        rows=load_jsonl(artifact/(name+"_sft.jsonl"))
        counts=[len(encode_record(tokenizer,row,config["max_sequence_length"])["input_ids"]) for row in rows]
        token_counts[name]={"records":len(rows),"min":min(counts),"max":max(counts),"total":sum(counts)}
    environment={"status":"PASSED","source_commit":lock["source_commit"],"artifact_validation":validation,
                 "dependency_lock_sha256":file_sha(source/"uv.lock"),"cuda":torch.version.cuda,"torch":torch.__version__,
                 "devices":devices,"model_type":model_config.model_type,"tokenizer_compatible":True,
                 "tokens":token_counts,"test_files_accessible":False,"fine_tuning_started":False,
                 "packages":{p:importlib.metadata.version(p) for p in ["torch","transformers","peft","accelerate","bitsandbytes","tokenizers"]}}
    work=Path('/kaggle/working')
    dump_json(work/"readiness.json",environment);print(json.dumps(environment),flush=True)
    if not lock["training_permitted"]:return
    auth=dict(lock["authorization"])
    auth.update(kaggle_environment_verified=True,dependency_lock_sha256=file_sha(source/"uv.lock"))
    auth_path=work/'training_authorization.json';dump_json(auth_path,auth)
    config['authorization_path']=str(auth_path)
    def status(stage,**values):
        event={"stage":stage,**values}
        with (work/'training_events.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(event)+"\n")
        print(json.dumps(event),flush=True)
    train(config,artifact,work/config["experiment_id"],status)


if __name__=="__main__":main()
