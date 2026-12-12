"""Render a local kernel pinned to reviewed source; this script never submits."""
from pathlib import Path
import argparse
import hashlib
import json
import re


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args=parser.parse_args()
    if not re.fullmatch("[a-f0-9]{40}",args.source_commit) or not re.fullmatch("[a-f0-9]{40}",args.model_revision):
        raise ValueError("Exact source and public model commits are required")
    if "train-only" not in args.dataset or "verified-python" in args.dataset:
        raise ValueError("Dedicated private TRAIN-only dataset required")
    from datamate.provenance import validate_artifacts
    validated=validate_artifacts(args.artifacts)
    digest=hashlib.sha256((args.artifacts/"artifact_hashes.json").read_bytes()).hexdigest()
    text=(Path(__file__).resolve().parents[1]/"kaggle/main.py").read_text(encoding="utf-8")
    text=text.replace('SOURCE_COMMIT = "RENDER_REQUIRED"',f'SOURCE_COMMIT = "{args.source_commit}"')
    text=text.replace('ARTIFACT_HASHES_SHA256 = "RENDER_REQUIRED"',f'ARTIFACT_HASHES_SHA256 = "{digest}"')
    text=text.replace('MODEL_REVISION = "RENDER_REQUIRED"',f'MODEL_REVISION = "{args.model_revision}"')
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"main.py").write_text(text,encoding="utf-8")
    metadata={"id":"tnhuyinh/datamate-train-only-readiness-v2","title":"DataMate TRAIN-only readiness v2",
              "code_file":"main.py","language":"python","kernel_type":"script","is_private":True,
              "enable_gpu":True,"enable_internet":True,"dataset_sources":[args.dataset],
              "competition_sources":[],"kernel_sources":[],"model_sources":[]}
    lock={"status":"PASSED","source_url":"https://github.com/shirmtry/datamate-sft-platform","source_commit":args.source_commit,
          "artifact_hashes_sha256":digest,"private_dataset":args.dataset,"dataset_uploaded":False,
          "model":"Qwen/Qwen2.5-Coder-7B-Instruct","model_revision":args.model_revision,
          "training_permitted":False,"submitted":False,"validation":validated}
    for name,data in [("kernel-metadata.json",metadata),("source_lock.json",lock)]:
        (args.output/name).write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(lock))


if __name__=="__main__":main()
