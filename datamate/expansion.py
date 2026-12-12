"""TRAIN-only expansion with recovered deterministic lineage and fresh execution."""
from __future__ import annotations

import argparse
import ast
import collections
import concurrent.futures
import importlib.util
import json
from pathlib import Path
import shutil
import threading
import time

from .answers import exact_match
from .context import build_messages
from .lineage import recover_normalized_origins, require_recovered_lineage
from .preparation import update_hashes
from .provenance import (TrainAllowlist, canonical, dump_json, dump_jsonl, file_sha, load_jsonl, sha, validate_artifacts)
from .sandbox import Sandbox


def expand(baseline, legacy, origin, normalizer, tokenizer_path, output, workers=4):
    start=time.monotonic()
    baseline,output=Path(baseline).resolve(),Path(output).resolve()
    validate_artifacts(baseline)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Preserve earlier expansion; new output root required")
    shutil.copytree(baseline,output)
    allow=TrainAllowlist.from_artifacts(output)
    module=ast.parse(Path(normalizer).read_text(encoding="utf-8"))
    for n in module.body:
        if isinstance(n,(ast.Import,ast.ImportFrom)):
            names=[n.module] if isinstance(n,ast.ImportFrom) else [a.name for a in n.names]
            if any(x not in {"re","sys","json","unicodedata","collections"} for x in names):
                raise ValueError("Upstream normalizer imports require review")
    spec=importlib.util.spec_from_file_location("reviewed_upstream_normalizer",normalizer)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    normalize=mod.Normalizer()
    origins,rejections=recover_normalized_origins(origin,allow.questions,normalize,file_sha(normalizer))
    allow.manifest["recovered_sql_lineage"]=origins
    allow.manifest["context_policy"]="complete-rules-compact-schema-v1"
    dump_json(output/"train_manifest.json",allow.manifest)
    proof_root=output/"provenance";proof_root.mkdir(exist_ok=True)
    shutil.copyfile(normalizer,proof_root/"upstream_normalizer.py")
    from tokenizers import Tokenizer
    tokenizer=Tokenizer.from_file(str(tokenizer_path))
    groups=collections.defaultdict(list)
    rejected=[]
    original_rows=load_jsonl(legacy)
    for line,row in enumerate(original_rows,1):
        try:
            q=allow.require(row.get("id"))
            code=row["messages"][-1]["content"]
            proof=require_recovered_lineage(q["id"],code,origins)
            if row.get("business_id")!=q["business_id"] or row.get("program_sha256")!=sha(code):
                raise ValueError("Reconstructed legacy candidate identity/hash mismatch")
            groups[q["business_id"]].append((q,code,proof))
        except Exception as exc:rejected.append({"id":row.get("id"),"reason":str(exc),"legacy_line":line})
    # Preserve baseline journals outside the current accepted set, never silently reuse them.
    dump_jsonl(output/"execution_journal.jsonl",[])
    journal=[];programs=[];train=[];dev=[];lock=threading.Lock()
    def work(item):
        business,candidates=item
        schema=(output/"cache/train"/(business+".schema.txt")).read_text(encoding="utf-8")
        with Sandbox(output/"cache","train",business,timeout=20) as sandbox:
            for q,code,proof in candidates:
                entry=allow.entries[q["id"]]
                outcome=sandbox.run(code,q)
                matched=bool(outcome.get("ok") and exact_match(outcome.get("answer"),allow.golds[q["id"]]))
                event={"id":q["id"],"source_split":"train","candidate_sha256":sha(q["id"]+code),"program_sha256":sha(code),
                       "question_sha256":entry["question_sha256"],"gold_sha256":entry["gold_sha256"],
                       "cache_sha256":allow.manifest["cache_files"][f"train/{business}.sqlite"],"outcome":outcome,
                       "matched_official_train_gold":matched,"sandbox":getattr(sandbox,'worker_status',{}),
                       "verification":"fresh_recovered_original_train_execution"}
                with lock:
                    journal.append(event)
                    with (output/"execution_journal.jsonl").open("a",encoding="utf-8") as stream:stream.write(canonical(event)+"\n")
                if not matched:
                    rejected.append({"id":q["id"],"candidate_sha256":event["candidate_sha256"],"reason":"ANSWER_MISMATCH" if outcome.get('ok') else "EXECUTION_FAILED","details":outcome.get('traceback')})
                    continue
                programs.append({**q,"source_split":"train","code":code,"program_sha256":sha(code),"question_sha256":entry["question_sha256"],
                                 "gold_sha256":entry["gold_sha256"],"execution_sha256":sha(canonical(event)),"lineage":proof,"decision":"PASSED"})
                messages=build_messages(q,output/"source",schema)+[{"role":"assistant","content":code}]
                token_count=len(tokenizer.encode("".join("<|im_start|>"+m['role']+"\n"+m['content']+"<|im_end|>\n" for m in messages)).ids)
                if token_count>8192:
                    rejected.append({"id":q["id"],"candidate_sha256":event["candidate_sha256"],"reason":"TOKEN_LIMIT_EXCEEDED","token_count":token_count,"program_verified":True})
                    continue
                row={**q,"source_split":"train","partition":entry['partition'],"expected":allow.golds[q['id']],"type":allow.golds[q['id']]['type'],
                     "messages":messages,"program_sha256":sha(code),"token_count":token_count,"verified":True,
                     "context_policy":allow.manifest['context_policy'],
                     "provenance":{"question_sha256":entry['question_sha256'],"gold_sha256":entry['gold_sha256'],
                                   "verification":"recovered_normalized_train_lineage","original_legacy_lineage":proof}}
                allow.validate_sft(row,{event['candidate_sha256']:event},partition=entry['partition'])
                (train if entry['partition']=='train' else dev).append(row)
        print(json.dumps({"business":business,"executed":len(journal),"matched":len(programs),"train_sft":len(train),"development_sft":len(dev)}),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        for _ in executor.map(work,sorted(groups.items())):pass
    dump_jsonl(output/"train_sft.jsonl",sorted(train,key=lambda r:r['id']))
    dump_jsonl(output/"development_sft.jsonl",sorted(dev,key=lambda r:r['id']))
    dump_jsonl(output/"verified_programs.jsonl",sorted(programs,key=lambda r:r['id']))
    dump_jsonl(output/"rejected_candidates.jsonl",rejected)
    accepted={r['id'] for r in train+dev};verified={r['id'] for r in programs};reasons={r['id']:r['reason'] for r in rejected}
    classification=[{"id":qid,"partition":allow.entries[qid]['partition'],"status":"HAS_VERIFIED_PROGRAM" if qid in accepted else reasons.get(qid,"NEEDS_SQL_SYNTHESIS"),
                     "verified_program_outside_sft":qid in verified and qid not in accepted,"question_sha256":allow.entries[qid]['question_sha256']} for qid in sorted(allow.questions)]
    dump_jsonl(output/"train_coverage.jsonl",classification)
    provenance={"status":"PASSED","normalizer_sha256":file_sha(normalizer),"origin_file_sha256":file_sha(origin),"normalization_proofs":len(origins),
                "origin_rows_rejected":rejections,"fresh_executions":len(journal),"matched_gold":len(programs),"test_records":0,
                "original_train_questions":len(allow.questions),"classification":dict(collections.Counter(r['status'] for r in classification))}
    dump_json(output/"provenance_report.json",provenance)
    report={"status":"PASSED","baseline":str(baseline),"train_sft":len(train),"development_sft":len(dev),"verified_programs":len(programs),
            "fresh_executions":len(journal),"rejected_candidates":len(rejected),"rejection_reasons":dict(collections.Counter(r['reason'] for r in rejected)),
            "source_questions":len(allow.questions),"test_ids_in_sft":0,"context_policy":allow.manifest['context_policy'],"elapsed_seconds":round(time.monotonic()-start,2),
            "training_permitted":False,"model_training_run":False}
    dump_json(output/"preparation_report.json",report)
    update_hashes(output)
    print(json.dumps(validate_artifacts(output)),flush=True)
    return report


def main():
    p=argparse.ArgumentParser()
    for name in ["baseline","legacy","origin","normalizer","tokenizer","output"]:p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--workers",type=int,default=4)
    a=p.parse_args();expand(a.baseline,a.legacy,a.origin,a.normalizer,a.tokenizer,a.output,a.workers)

if __name__=="__main__":main()
