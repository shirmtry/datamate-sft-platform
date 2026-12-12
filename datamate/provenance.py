"""Fail-closed TRAIN identity, content, split, and execution provenance checks."""
from __future__ import annotations

import hashlib
import ast
import json
from pathlib import Path
import re
import unicodedata

TEST_SPLITS = frozenset({"public_test", "private_test", "private_test_v2"})
POLICY = "strict-train-only-v2"


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_jsonl(path):
    rows = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"Blank JSONL line: {path}:{number}")
            try:
                row = json.loads(line, parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid JSONL: {path}:{number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"JSONL object required: {path}:{number}")
            rows.append(row)
    return rows


def dump_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def dump_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(canonical(row) + "\n" for row in rows), encoding="utf-8")


def index_unique(rows, label):
    index = {}
    for row in rows:
        identifier = row.get("id")
        if not isinstance(identifier, str) or not identifier or identifier in index:
            raise ValueError(f"Missing or duplicate {label} ID: {identifier}")
        index[identifier] = row
    return index


def assert_train_path(path):
    from .paths import reject_evaluation_path
    reject_evaluation_path(path)
    path = Path(path).resolve()
    if any(part.lower() in TEST_SPLITS for part in path.parts):
        raise ValueError("Evaluation directory is forbidden in TRAIN preparation")
    if not path.is_dir() or path.name != "train":
        raise ValueError("Explicit original TRAIN directory required")
    for item in path.rglob("*"):
        if item.is_symlink() or getattr(item, "is_junction", lambda: False)():
            raise ValueError("TRAIN input cannot contain symbolic links or junctions")
        if not item.resolve().is_relative_to(path):
            raise ValueError("TRAIN input leaves allowlisted directory")
    return path


def group_key(question):
    normalized = " ".join(unicodedata.normalize("NFC", question["question"]).casefold().split())
    return sha(canonical([question["business_id"], question["as_of_date"], normalized]))


def development_split(questions, seed=42):
    """Freeze all original TRAIN IDs before candidate selection; group duplicates."""
    groups = sorted({group_key(q) for q in questions.values()}, key=lambda g: sha(f"{seed}:{g}"))
    dev_groups = set(groups[:max(1, round(len(groups) * .1))])
    development = sorted(qid for qid,q in questions.items() if group_key(q) in dev_groups)
    train = sorted(set(questions) - set(development))
    return {"policy": POLICY, "source_split": "train", "seed": seed,
            "method": "SHA256(seed:group); 10% groups; business/date/NFC-casefold-whitespace question grouped",
            "groups": len(groups), "train_ids": train, "development_ids": development,
            "train_count": len(train), "development_count": len(development),
            "assignment_sha256": sha(canonical({"train": train, "development": development}))}


class TrainAllowlist:
    def __init__(self, manifest, questions, golds):
        self.manifest = manifest
        if manifest.get("policy") != POLICY or manifest.get("source_split") != "train":
            raise ValueError("TRAIN provenance manifest required")
        self.questions = index_unique(questions, "question")
        self.golds = index_unique(golds, "gold")
        self.entries = index_unique(manifest["records"], "manifest")
        if set(self.questions) != set(self.golds) or set(self.questions) != set(self.entries):
            raise ValueError("TRAIN question/gold/allowlist ID sets differ")
        for qid, question in self.questions.items():
            if not {"id", "question", "as_of_date", "business_id"} <= question.keys():
                raise ValueError("Missing official TRAIN question fields")
            entry = self.entries[qid]
            if entry.get("question_sha256") != sha(canonical(question)) or entry.get("gold_sha256") != sha(canonical(self.golds[qid])):
                raise ValueError("TRAIN question/gold checksum mismatch")

    @classmethod
    def from_artifacts(cls, root):
        root = Path(root)
        manifest = json.loads((root / "train_manifest.json").read_text(encoding="utf-8"))
        for relative, expected in manifest["source_files"].items():
            path = (root / "source" / relative).resolve()
            if not path.is_relative_to((root / "source").resolve()) or file_sha(path) != expected:
                raise ValueError("TRAIN source checksum mismatch: " + relative)
        return cls(manifest, load_jsonl(root / "source/questions.jsonl"), load_jsonl(root / "source/answers.jsonl"))

    def require(self, identifier, partition=None, split=None):
        if split is not None and split != "train":
            raise ValueError("Evaluation split forbidden: " + str(split))
        if identifier not in self.questions:
            raise ValueError("ID is outside original TRAIN allowlist: " + str(identifier))
        if partition is not None and self.entries[identifier]["partition"] != partition:
            raise ValueError("ID is in held-out TRAIN development partition")
        return self.questions[identifier]

    def validate_sft(self, row, journal, partition=None):
        from .answers import exact_match
        from .sandbox import check_code
        q = self.require(row.get("id"), partition, row.get("source_split"))
        required = {"business_id", "as_of_date", "question", "expected", "messages", "program_sha256", "source_split", "provenance"}
        if not required <= row.keys() or row["source_split"] != "train":
            raise ValueError("Missing SFT fields or TRAIN provenance")
        if any(row[k] != q[k] for k in ("business_id", "as_of_date", "question")):
            raise ValueError("SFT question differs from original TRAIN")
        if row.get("partition") not in (None, self.entries[q["id"]]["partition"]):
            raise ValueError("SFT partition differs from original TRAIN assignment")
        messages = row["messages"]
        if [m.get("role") for m in messages] != ["system", "user", "assistant"] or any(not isinstance(m.get("content"), str) or not m["content"].strip() for m in messages):
            raise ValueError("Invalid SFT messages")
        if q["question"] not in messages[1]["content"] or q["as_of_date"] not in messages[1]["content"]:
            raise ValueError("SFT prompt lacks official TRAIN question/date")
        code = messages[-1]["content"]
        check_code(code)
        if row["program_sha256"] != sha(code):
            raise ValueError("SFT program checksum mismatch")
        proof = row["provenance"]
        if proof.get("question_sha256") != self.entries[q["id"]]["question_sha256"] or proof.get("gold_sha256") != self.entries[q["id"]]["gold_sha256"]:
            raise ValueError("SFT provenance checksum mismatch")
        if proof.get("verification") == "fresh_independent_sandbox_execution":
            calls = [n for n in ast.walk(ast.parse(code)) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=="sql_answer"]
            if len(calls)!=1 or not calls[0].args or not isinstance(calls[0].args[0],ast.Constant) or not isinstance(calls[0].args[0].value,str):
                raise ValueError("Legacy SQL lineage missing")
            lineage = self.manifest.get("legacy_sql_lineage",{}).get(sha(q["id"]+calls[0].args[0].value.strip()))
            if not lineage or proof.get("original_legacy_lineage") != lineage:
                raise ValueError("Original upstream TRAIN prompt/SQL provenance missing")
        elif proof.get("verification") == "recovered_normalized_train_lineage":
            from .lineage import require_recovered_lineage
            lineage = require_recovered_lineage(q["id"], code, self.manifest.get("recovered_sql_lineage", {}))
            if proof.get("original_legacy_lineage") != lineage or lineage.get("original_train_question_sha256") != proof["question_sha256"]:
                raise ValueError("Recovered TRAIN provenance differs from original question")
        elif proof.get("verification") == "deterministic_train_synthesis":
            evidence = self.manifest.get("deterministic_programs", {}).get(sha(q["id"]+code))
            if not evidence or evidence.get("question_sha256") != proof["question_sha256"]:
                raise ValueError("Deterministic TRAIN synthesis proof missing")
        elif proof.get("verification") != "external_api_fresh_sandbox_execution":
            raise ValueError("Unsupported candidate provenance")
        signature = sha(q["id"] + code)
        evidence = journal.get(signature)
        if not evidence or evidence.get("source_split") != "train" or evidence.get("id") != q["id"] or evidence.get("program_sha256") != sha(code):
            raise ValueError("Missing matching TRAIN execution evidence")
        if evidence.get("question_sha256") != proof["question_sha256"] or evidence.get("gold_sha256") != proof["gold_sha256"] or evidence.get("cache_sha256") != self.manifest["cache_files"].get("train/" + q["business_id"] + ".sqlite"):
            raise ValueError("Execution provenance mismatch")
        outcome = evidence.get("outcome", {})
        if not outcome.get("ok") or not evidence.get("matched_official_train_gold") or not exact_match(outcome.get("answer"), self.golds[q["id"]]):
            raise ValueError("Candidate did not execute and match official TRAIN gold")
        if canonical(row["expected"]) != canonical(self.golds[q["id"]]):
            raise ValueError("SFT gold differs from official TRAIN gold")
        return True


def validate_artifacts(root):
    root = Path(root)
    allow = TrainAllowlist.from_artifacts(root)
    expected = json.loads((root / "artifact_hashes.json").read_text(encoding="utf-8"))["files"]
    for relative, digest in expected.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()) or file_sha(path) != digest:
            raise ValueError("Artifact hash mismatch: " + relative)
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and p.name != "artifact_hashes.json"}
    if actual != set(expected):
        raise ValueError("Unexpected or missing files in TRAIN artifact root")
    if any(any(part.lower() in TEST_SPLITS for part in Path(p).parts) for p in actual):
        raise ValueError("Evaluation data is forbidden in TRAIN artifacts")
    for relative, digest in allow.manifest["cache_files"].items():
        if file_sha(root / "cache" / relative) != digest:
            raise ValueError("Cache checksum mismatch: " + relative)
    journal = {r["candidate_sha256"]: r for r in load_jsonl(root / "execution_journal.jsonl")}
    split = json.loads((root / "development_split_manifest.json").read_text(encoding="utf-8"))
    if split != development_split(allow.questions, split["seed"]):
        raise ValueError("Development split differs from deterministic original TRAIN split")
    all_ids = set()
    counts = {}
    for filename, partition in (("train_sft.jsonl", "train"), ("development_sft.jsonl", "development")):
        rows = load_jsonl(root / filename)
        index_unique(rows, filename)
        for row in rows:
            allow.validate_sft(row, journal, partition=partition)
            if row["id"] in all_ids:
                raise ValueError("SFT train/development overlap")
            all_ids.add(row["id"])
        counts[partition] = len(rows)
    if counts["train"] == 0 or counts["development"] == 0:
        raise ValueError("Empty training or development SFT")
    return {"status": "PASSED", "original_train": len(allow.questions), "sft_counts": counts,
            "test_ids_in_sft": 0, "hashes_verified": len(expected), "execution_records": len(journal)}
