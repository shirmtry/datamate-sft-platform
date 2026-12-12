"""Immutable model/checkpoint loading and experiment recovery validation."""
from pathlib import Path
import json
import re

from .provenance import file_sha


def validate_checkpoint(root, expected_files):
    root=Path(root).resolve()
    if not expected_files:
        raise ValueError("Checkpoint file hashes required")
    for name,digest in expected_files.items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or file_sha(path)!=digest:
            raise ValueError("Checkpoint identity mismatch")
    if 'adapter_config.json' not in expected_files or not any(n.endswith('.safetensors') for n in expected_files):
        raise ValueError("Adapter configuration and safe weights required")
    return root


def restore_experiment(checkpoint, source_sha, artifact_sha):
    root=Path(checkpoint)
    identity=json.loads((root/'experiment_identity.json').read_text(encoding='utf-8'))
    if identity.get('source_sha')!=source_sha or identity.get('artifact_sha')!=artifact_sha:
        raise ValueError("Checkpoint belongs to a different source or training manifest")
    state=json.loads((root/'trainer_state.json').read_text(encoding='utf-8'))
    if type(state.get('global_step')) is not int or state['global_step']<0:
        raise ValueError("Invalid checkpoint training step")
    return state


def load_frozen_model(manifest):
    if manifest.get('status') not in {'VERIFIED','PASSED'} or not re.fullmatch('[a-f0-9]{40}',manifest.get('base_revision','')):
        raise RuntimeError("Verified immutable candidate model manifest required")
    root=validate_checkpoint(manifest['adapter_root'],manifest['adapter_files'])
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import PeftModel
    import torch
    tokenizer=AutoTokenizer.from_pretrained(manifest['base_model'],revision=manifest['base_revision'],trust_remote_code=False)
    base=AutoModelForCausalLM.from_pretrained(manifest['base_model'],revision=manifest['base_revision'],trust_remote_code=False,torch_dtype=torch.float16,device_map='auto')
    model=PeftModel.from_pretrained(base,str(root),is_trainable=False)
    model.eval()
    return model,tokenizer
