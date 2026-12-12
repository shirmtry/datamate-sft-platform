"""Prepared Kaggle TRAIN-only kernel. Source and artifacts are hash pinned."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

# The render script replaces these constants using the reviewed private lock.
SOURCE_COMMIT = "RENDER_REQUIRED"
ARTIFACT_HASHES_SHA256 = "RENDER_REQUIRED"
MODEL_REVISION = "RENDER_REQUIRED"
TRAINING_PERMITTED = False
TRAINING_AUTHORIZATION = None


def main():
    if len(SOURCE_COMMIT) != 40 or len(ARTIFACT_HASHES_SHA256) != 64 or len(MODEL_REVISION) != 40:
        raise RuntimeError("An exact reviewed source/artifact/model lock must be rendered first")
    input_root = Path("/kaggle/input")
    manifests = list(input_root.rglob("artifact_hashes.json"))
    if len(manifests) != 1:
        raise RuntimeError("Exactly one private TRAIN-only artifact mount required")
    manifest = manifests[0]
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != ARTIFACT_HASHES_SHA256:
        raise RuntimeError("Private TRAIN artifact lock mismatch")
    source = Path("/tmp/datamate_source")
    subprocess.run(["git", "clone", "https://github.com/shirmtry/datamate-sft-platform.git", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "checkout", "--detach", SOURCE_COMMIT], check=True)
    actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if actual != SOURCE_COMMIT:
        raise RuntimeError("Public source commit mismatch")
    # Install the reviewed lock into a separate Python 3.11 environment. The
    # notebook image's CUDA 13 PyTorch is incompatible with this bnb release.
    bootstrap = Path("/tmp/datamate_uv")
    subprocess.run([sys.executable,"-m","pip","install","--disable-pip-version-check",
                    "--target",str(bootstrap),"uv==0.9.17"],check=True)
    env = dict(os.environ, UV_PROJECT_ENVIRONMENT="/tmp/datamate_venv", UV_CACHE_DIR="/tmp/datamate_uv_cache",
               HF_HOME="/tmp/datamate_hf", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
               PYTHONPATH=str(bootstrap))
    subprocess.run([sys.executable,"-m","uv","sync","--frozen","--extra","train","--extra","test",
                    "--python","3.11"],cwd=source,env=env,check=True)
    runner=source/"scripts/kaggle_baseline.py"
    lock={"source_commit":SOURCE_COMMIT,"artifact_hashes_sha256":ARTIFACT_HASHES_SHA256,
          "model_revision":MODEL_REVISION,"training_permitted":TRAINING_PERMITTED,
          "authorization":TRAINING_AUTHORIZATION,"artifact_root":str(manifest.parent)}
    lock_path=Path("/kaggle/working/runtime_lock.json")
    lock_path.write_text(json.dumps(lock,indent=2),encoding="utf-8")
    subprocess.run(["/tmp/datamate_venv/bin/python",str(runner),"--lock",str(lock_path)],
                   cwd=source,env=env,check=True)



if __name__ == "__main__":
    main()
