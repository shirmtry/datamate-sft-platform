"""Prepare independently verified SFT using explicit original TRAIN inputs only."""
from __future__ import annotations

import argparse
import ast
import collections
import concurrent.futures
import json
from pathlib import Path
import re
import shutil
import time
import threading

from .answers import exact_match
from .context import build_messages
from .provenance import (POLICY, TrainAllowlist, assert_train_path, canonical, development_split,
                         dump_json, dump_jsonl, file_sha, index_unique, load_jsonl, sha, validate_artifacts)
from .sandbox import Sandbox


def update_hashes(output):
    output = Path(output)
    files = {str(p.relative_to(output)).replace("\\", "/"): file_sha(p)
             for p in sorted(output.rglob("*")) if p.is_file() and p.name != "artifact_hashes.json"}
    dump_json(output / "artifact_hashes.json", {"algorithm": "sha256", "files": files})


def original_legacy_index(origin_path, questions):
    """Match original upstream prompts, never trust a later reconstructed prompt."""
    by_program = {}
    rejected = []
    digest = file_sha(origin_path)
    for line, row in enumerate(load_jsonl(origin_path), 1):
        q = questions.get(row.get("id"))
        try:
            if not q or row.get("business_id") != q["business_id"]:
                raise ValueError("Original legacy ID/business is outside TRAIN provenance")
            user = next(m["content"] for m in row["messages"] if m["role"] == "user")
            date = q["as_of_date"]
            dates = [date, date.replace("-", ""), "/".join(reversed(date.split("-")))]
            if q["question"] not in user or not any(d in user for d in dates):
                raise ValueError("Original legacy prompt lacks exact official TRAIN question/date")
            content = row["messages"][-1]["content"].strip()
            if row["messages"][-1]["role"] != "assistant":
                raise ValueError("Original legacy assistant program missing")
            if content.startswith("{"):
                content = json.loads(content).get("sql", "")
            sql = re.sub(r"^```(?:sql)?\s*|\s*```$", "", content, flags=re.I).strip()
            if not re.match(r"(?is)^(SELECT|WITH)\b", sql):
                raise ValueError("Original legacy candidate is not read-only SQL")
            by_program[(q["id"], sql)] = {"origin_file_sha256": digest, "origin_line": line, "origin_prompt_sha256": sha(user)}
        except Exception as exc:
            rejected.append({"id":row.get("id"), "origin_line":line, "reason":str(exc)})
    return by_program, rejected


def require_original_lineage(identifier, code, origins):
    tree = ast.parse(code)
    calls = [n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=="sql_answer"]
    if len(calls) != 1 or not calls[0].args or not isinstance(calls[0].args[0],ast.Constant) or not isinstance(calls[0].args[0].value,str):
        raise ValueError("Legacy candidate lacks an exact original SQL program lineage")
    proof = origins.get((identifier, calls[0].args[0].value.strip()))
    if not proof:
        raise ValueError("Rejected: no exact original TRAIN prompt and SQL lineage")
    return proof


def prepare(train_root, cache_root, candidates_path, output, tokenizer_path, max_tokens=8192, resume=False, workers=4, cache_loader=None, legacy_origin=None, verified_artifacts=None):
    started = time.monotonic()
    train_root = assert_train_path(train_root)
    output, cache_root = Path(output).resolve(), Path(cache_root).resolve()
    if output.exists() and any(output.iterdir()) and not resume:
        raise ValueError("Preserve completed preparation; use a new output directory")
    if any(p.lower() in {"public_test", "private_test", "private_test_v2"} for p in cache_root.parts):
        raise ValueError("Evaluation cache forbidden")
    output.mkdir(parents=True, exist_ok=True)
    questions = index_unique(load_jsonl(train_root / "questions.jsonl"), "question")
    golds = index_unique(load_jsonl(train_root / "answers.jsonl"), "gold")
    if set(questions) != set(golds):
        raise ValueError("Original TRAIN question/gold IDs differ")
    split = development_split(questions)
    dev_ids = set(split["development_ids"])
    source_files = {}
    for path in sorted(train_root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(train_root)
        source_files[relative.as_posix()] = file_sha(path)
        destination = output / "source" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if file_sha(destination) != source_files[relative.as_posix()]:
                raise ValueError("Preserved source changed; resume denied")
        else:
            shutil.copyfile(path, destination)
    cache_files = {}
    # Never copy a legacy cache until the complete original-source fingerprint matches.
    from . import sql_runtime, parsers
    loader = Path(cache_loader or sql_runtime.__file__)
    if ast.dump(ast.parse(loader.read_text(encoding="utf-8"))) != ast.dump(ast.parse(Path(sql_runtime.__file__).read_text(encoding="utf-8"))):
        raise ValueError("Cache loader differs from current loader semantics")
    for business in sorted({q["business_id"] for q in questions.values()}):
        if not business.replace("_", "").isalnum():
            raise ValueError("Invalid TRAIN business ID")
        business_root = train_root / "data" / business
        hashes = {f.name: file_sha(f) for f in sorted(business_root.iterdir()) if f.is_file()}
        hashes["calendar.csv"] = file_sha(train_root / "calendar.csv")
        hashes["loader.py"] = file_sha(loader)
        hashes["parsers.py"] = file_sha(parsers.__file__)
        fingerprint = sha(json.dumps(hashes, sort_keys=True))
        marker = json.loads((cache_root / f"{business}.manifest.json").read_text(encoding="utf-8"))
        if marker.get("source_fingerprint") != fingerprint:
            raise ValueError("Legacy cache lacks matching original TRAIN provenance: " + business)
        for extension in ("sqlite", "schema.txt", "manifest.json"):
            relative = f"train/{business}.{extension}"
            source = cache_root / f"{business}.{extension}"
            destination = output / "cache" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                if file_sha(destination) != file_sha(source):
                    raise ValueError("Preserved cache changed; resume denied")
            else:
                shutil.copyfile(source, destination)
            cache_files[relative] = file_sha(destination)
    records = [{"id": qid, "source_split": "train", "partition": "development" if qid in dev_ids else "train",
                "question_sha256": sha(canonical(q)), "gold_sha256": sha(canonical(golds[qid])),
                "business_id": q["business_id"], "as_of_date": q["as_of_date"]}
               for qid, q in sorted(questions.items())]
    manifest = {"policy": POLICY, "source_split": "train", "original_train_root": str(train_root),
                "questions": len(questions), "source_files": source_files, "cache_files": cache_files,
                "records": records, "source_questions_sha256": file_sha(train_root / "questions.jsonl"),
                "source_answers_sha256": file_sha(train_root / "answers.jsonl"), "test_records_permitted": False}
    dump_json(output / "train_manifest.json", manifest)
    dump_json(output / "development_split_manifest.json", split)
    allow = TrainAllowlist(manifest, list(questions.values()), list(golds.values()))
    if legacy_origin is None:
        raise ValueError("Original upstream legacy candidate file is required for provenance")
    origins, origin_rejections = original_legacy_index(legacy_origin, questions)
    manifest["legacy_sql_lineage"] = {sha(identifier + sql): proof for (identifier,sql),proof in origins.items()}
    dump_json(output / "train_manifest.json", manifest)
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    # Only an ID, program and content identity from legacy rows are considered;
    # prompts, old expected answers, claims of verification are never reused.
    legacy_digest = file_sha(candidates_path)
    legacy = load_jsonl(candidates_path)
    rejected, by_business = [], collections.defaultdict(list)
    seen, seen_candidates = set(), set()
    for line, row in enumerate(legacy, 1):
        try:
            q = allow.require(row.get("id"))
            if row.get("business_id") != q["business_id"] or row.get("as_of_date") != q["as_of_date"]:
                raise ValueError("Legacy candidate lacks original TRAIN metadata provenance")
            if row["id"] in seen:
                raise ValueError("Duplicate legacy ID")
            user = next(m["content"] for m in row["messages"] if m["role"] == "user")
            if q["question"] not in user or q["as_of_date"] not in user:
                raise ValueError("Legacy prompt does not contain exact original TRAIN question/date")
            code = row["messages"][-1]["content"]
            if row["messages"][-1]["role"] != "assistant" or sha(code) != row.get("program_sha256"):
                raise ValueError("Legacy program hash mismatch")
            lineage = require_original_lineage(row["id"], code, origins)
            signature = sha(row["id"] + code)
            if signature in seen_candidates:
                raise ValueError("Duplicate legacy candidate")
            seen.add(row["id"])
            seen_candidates.add(signature)
            by_business[q["business_id"]].append((q, code, line, lineage))
        except Exception as exc:
            rejected.append({"id": row.get("id"), "legacy_line": line, "reason": str(exc), "source_sha256": legacy_digest})
    train, development = [], []
    journal_path = output / "execution_journal.jsonl"
    journal_path.touch()
    journal = load_jsonl(journal_path)
    resumed = {r["candidate_sha256"]:r for r in journal}
    resumed_count = len(journal)
    imported_count = 0
    imported = {}
    if verified_artifacts:
        validate_artifacts(verified_artifacts)
        imported = {r["candidate_sha256"]:r for r in load_jsonl(Path(verified_artifacts)/"execution_journal.jsonl")}
    journal_lock = threading.Lock()
    def verify_business(item):
        nonlocal imported_count
        business, candidates = item
        schema = (output / "cache/train" / f"{business}.schema.txt").read_text(encoding="utf-8")
        with Sandbox(output / "cache", "train", business, timeout=20) as sandbox:
            for q, code, line, lineage in candidates:
                entry = allow.entries[q["id"]]
                prior = resumed.get(sha(q["id"] + code)) or imported.get(sha(q["id"] + code))
                if prior and (prior.get("question_sha256") != entry["question_sha256"] or prior.get("gold_sha256") != entry["gold_sha256"]
                              or prior.get("cache_sha256") != cache_files[f"train/{business}.sqlite"] or prior.get("program_sha256") != sha(code)):
                    raise ValueError("Resumed execution provenance changed")
                outcome = prior["outcome"] if prior else sandbox.run(code, q)
                matched = bool(outcome.get("ok") and exact_match(outcome.get("answer"), golds[q["id"]]))
                event = {"id": q["id"], "source_split": "train", "candidate_sha256": sha(q["id"] + code),
                         "program_sha256": sha(code), "question_sha256": entry["question_sha256"],
                         "gold_sha256": entry["gold_sha256"], "cache_sha256": cache_files[f"train/{business}.sqlite"],
                         "outcome": outcome, "matched_official_train_gold": matched,
                         "sandbox": prior["sandbox"] if prior else sandbox.worker_status, "verification": "fresh_independent_sandbox_execution"}
                if event["candidate_sha256"] not in resumed:
                    with journal_lock:
                        imported_count += bool(prior)
                        journal.append(event)
                        with journal_path.open("a", encoding="utf-8") as stream:
                            stream.write(canonical(event) + "\n")
                if not matched:
                    rejected.append({"id": q["id"], "legacy_line": line, "reason": outcome.get("traceback", "official_train_gold_mismatch"), "candidate_sha256": event["candidate_sha256"]})
                    continue
                messages = build_messages(q, output / "source", schema) + [{"role": "assistant", "content": code}]
                text = "".join("<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n" for m in messages)
                token_count = len(tokenizer.encode(text).ids)
                if token_count > max_tokens:
                    rejected.append({"id": q["id"], "legacy_line": line, "reason": "token_budget_exceeded_no_truncation", "token_count": token_count, "candidate_sha256": event["candidate_sha256"]})
                    continue
                record = {**q, "source_split": "train", "partition": entry["partition"], "expected": golds[q["id"]],
                          "type": golds[q["id"]]["type"], "messages": messages, "program_sha256": sha(code),
                          "token_count": token_count, "verified": True,
                          "provenance": {"question_sha256": entry["question_sha256"], "gold_sha256": entry["gold_sha256"],
                                         "legacy_file_sha256": legacy_digest, "legacy_line": line,
                                         "original_legacy_lineage": lineage,
                                         "verification": "fresh_independent_sandbox_execution"}}
                allow.validate_sft(record, {event["candidate_sha256"]: event}, partition=entry["partition"])
                (development if q["id"] in dev_ids else train).append(record)
        print(json.dumps({"business": business, "executions": len(journal), "train_sft": len(train), "development_sft": len(development)}), flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        for result in executor.map(verify_business, sorted(by_business.items())):
            pass
    dump_jsonl(output / "train_sft.jsonl", sorted(train, key=lambda r:r["id"]))
    dump_jsonl(output / "development_sft.jsonl", sorted(development, key=lambda r:r["id"]))
    dump_jsonl(output / "rejected_candidates.jsonl", rejected)
    report = {"status": "PASSED", "policy": POLICY, "original_train_questions": len(questions), "original_train_answers": len(golds),
              "legacy_candidates_inspected": len(legacy), "legacy_provenance_accepted_for_execution": sum(map(len, by_business.values())),
              "fresh_executions": len(journal)-resumed_count-imported_count, "execution_evidence_records":len(journal),
              "resumed_execution_records":resumed_count, "imported_verified_execution_records":imported_count,
              "matched_train_gold": sum(x["matched_official_train_gold"] for x in journal),
              "train_sft": len(train), "development_sft": len(development), "rejected_candidates": len(rejected),
              "rejection_reasons": dict(collections.Counter(x["reason"] for x in rejected)),
              "train_allowlist": len(split["train_ids"]), "development_allowlist": len(dev_ids), "test_records_in_sft": 0,
              "max_tokens": max_tokens, "elapsed_seconds": round(time.monotonic() - started, 2),
              "training_permitted": False, "training_permission_reason": "Milestone acceptance gates not yet satisfied",
              "legacy_candidates_source": str(Path(candidates_path).resolve()), "legacy_sha256": file_sha(candidates_path)}
    report.update({"original_legacy_origin_sha256":file_sha(legacy_origin), "original_legacy_prompt_rows_rejected":len(origin_rejections),
                   "exact_original_prompt_sql_lineage_required":True, "imported_verified_journal":str(verified_artifacts) if verified_artifacts else None})
    dump_json(output / "preparation_report.json", report)
    update_hashes(output)
    validation = validate_artifacts(output)
    print(json.dumps(validation), flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-root", type=Path, required=True)
    p.add_argument("--cache-train", type=Path, required=True)
    p.add_argument("--legacy-candidates", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cache-loader", type=Path)
    p.add_argument("--legacy-origin", type=Path, required=True)
    p.add_argument("--verified-artifacts", type=Path)
    a = p.parse_args()
    prepare(a.train_root, a.cache_train, a.legacy_candidates, a.output, a.tokenizer, resume=a.resume, workers=a.workers, cache_loader=a.cache_loader, legacy_origin=a.legacy_origin, verified_artifacts=a.verified_artifacts)


if __name__ == "__main__":
    main()
