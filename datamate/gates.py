"""Kaggle TRAIN isolation and independent per-set release acceptance gates."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import zipfile

from .provenance import TEST_SPLITS, file_sha, validate_artifacts

REQUIRED = {"public_test": (981, 1000), "private_test": (491, 500), "private_test_v2": (491, 500)}


def test_path(value):
    try:
        return any(p.lower() in TEST_SPLITS for p in Path(os.fsdecode(value)).parts)
    except (TypeError, ValueError):
        return False


def inspect_inputs(input_root, artifacts):
    root, artifacts = Path(input_root).resolve(), Path(artifacts).resolve()
    if not artifacts.is_relative_to(root):
        raise ValueError("Artifacts must be an explicit Kaggle input mount")
    hashes = json.loads((artifacts / "artifact_hashes.json").read_text(encoding="utf-8"))["files"]
    allowed = {str((artifacts / p).resolve()) for p in hashes} | {str(artifacts / "artifact_hashes.json")}
    # No other dataset, archive, labels, or extra mount may be visible to training.
    for path in root.rglob("*"):
        if test_path(path) or path.is_symlink() or getattr(path, "is_junction", lambda:False)():
            raise ValueError("Evaluation folders or links are visible to training")
        if path.is_file() and str(path.resolve()) not in allowed:
            raise ValueError("Unexpected Kaggle training input: " + path.name)
        if path.is_file() and path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                if any(test_path(x) for x in archive.namelist()):
                    raise ValueError("Archive contains evaluation data")
    return validate_artifacts(artifacts)


def install_test_read_guard():
    def guard(event, args):
        if event == "open" and args and test_path(args[0]):
            raise PermissionError("Training process cannot access evaluation files")
        if event in {"os.chdir", "os.listdir", "os.scandir"} and args and test_path(args[0]):
            raise PermissionError("Training process cannot access evaluation folders")
    sys.addaudithook(guard)


def training_gate(artifacts, authorization, input_root="/kaggle/input"):
    if sys.platform != "linux" or not Path("/kaggle/working").is_dir() or not os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        raise RuntimeError("Actual model training is permitted on Kaggle only")
    auth = json.loads(Path(authorization).read_text(encoding="utf-8"))
    required = ("preparation_validated", "synthetic_tests_passed", "github_public_commit_verified",
                "legacy_jobs_retired", "kaggle_environment_verified")
    if auth.get("training_permitted") is not True or not all(auth.get(k) is True for k in required):
        raise RuntimeError("Training authorization gates are not satisfied")
    if auth.get("artifact_hashes_sha256") != file_sha(Path(artifacts) / "artifact_hashes.json"):
        raise RuntimeError("Training authorization does not bind these artifacts")
    import subprocess
    source_root = Path(__file__).resolve().parents[1]
    actual = subprocess.check_output(["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True).strip()
    if actual != auth.get("source_commit"):
        raise RuntimeError("Training authorization does not bind this source commit")
    if file_sha(source_root / "uv.lock") != auth.get("dependency_lock_sha256"):
        raise RuntimeError("Training dependency lock differs from authorization")
    result = inspect_inputs(input_root, artifacts)
    install_test_read_guard()
    from .paths import install_train_read_policy
    # Kaggle's Ubuntu image exposes /lib and /etc/localtime as symlinks. Allow
    # their resolved runtime targets through /usr without admitting symlinked
    # training inputs or evaluation paths.
    runtime_roots = [Path(p).resolve() for p in
                     [sys.prefix,Path(__file__).resolve().parents[1],'/usr','/dev','/proc','/sys','/etc/ssl']]
    install_train_read_policy([artifacts],['/kaggle/working','/tmp'],runtime_roots)
    return result


def release_gate(manifest):
    """Scores must remain separate and bind the same immutable Kaggle model."""
    if manifest.get("docker_build_count") != 0 or manifest.get("maximum_docker_builds") != 1:
        raise ValueError("One-time Docker build lock is closed")
    model = manifest.get("frozen_model_sha256")
    if not isinstance(model, str) or len(model) != 64:
        raise ValueError("Frozen accepted model hash is required")
    scores = manifest.get("scores", {})
    for split, (minimum, count) in REQUIRED.items():
        result = scores.get(split, {})
        if not (result.get("official_scorer_authorized") is True and result.get("inference_environment") == "Kaggle"
                and result.get("model_sha256") == model and result.get("total") == count
                and type(result.get("correct")) is int and minimum <= result["correct"] <= count
                and isinstance(result.get("inference_evidence_sha256"), str) and len(result["inference_evidence_sha256"]) == 64
                and isinstance(result.get("official_score_evidence_sha256"), str) and len(result["official_score_evidence_sha256"]) == 64):
            raise ValueError("Independent acceptance failed or missing: " + split)
    return True
