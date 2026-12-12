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
    source = Path("/kaggle/working/source")
    subprocess.run(["git", "clone", "https://github.com/shirmtry/datamate-sft-platform.git", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "checkout", "--detach", SOURCE_COMMIT], check=True)
    actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if actual != SOURCE_COMMIT:
        raise RuntimeError("Public source commit mismatch")
    sys.path.insert(0, str(source))
    from datamate.gates import inspect_inputs, install_test_read_guard
    validation = inspect_inputs(input_root, manifest.parent)
    install_test_read_guard()
    import torch
    environment = {"status": "PASSED" if torch.cuda.is_available() else "BLOCKED",
                   "torch": torch.__version__, "cuda": torch.cuda.is_available(),
                   "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                   "source_commit": SOURCE_COMMIT, "artifact_validation": validation,
                   "fine_tuning_started": False}
    Path("/kaggle/working/readiness.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    if not TRAINING_PERMITTED:
        print(json.dumps(environment))
        return
    # Training permission must be independently bound to the exact artifacts.
    from datamate.training import train
    config = json.loads((source / "kaggle/config.json").read_text(encoding="utf-8"))
    config["model_revision"] = MODEL_REVISION
    if not isinstance(TRAINING_AUTHORIZATION, dict) or TRAINING_AUTHORIZATION.get("source_commit") != SOURCE_COMMIT:
        raise RuntimeError("Reviewed training authorization must bind this public source commit")
    # Keep authorization outside the hash-bound artifact root to avoid circular hashes.
    authorization = Path("/kaggle/working/training_authorization.json")
    authorization.write_text(json.dumps(TRAINING_AUTHORIZATION), encoding="utf-8")
    config["authorization_path"] = str(authorization)
    train(config, manifest.parent, Path("/kaggle/working"), lambda stage, **kw: print(json.dumps({"stage":stage, **kw})))


if __name__ == "__main__":
    main()
