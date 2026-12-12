"""Separate Kaggle evaluator; gold remains local and only aggregates are exported."""
from __future__ import annotations

import datetime as dt
import json
import math
import os
from pathlib import Path
import sys

from .answers import exact_match
from .context import build_messages
from .inference import solve
from .provenance import dump_json, file_sha, index_unique, load_jsonl, sha, canonical
from .sandbox import Sandbox

COUNTS = {"public_test":1000,"private_test":500,"private_test_v2":500}


def require_official_scorer(config, split, question_hash):
    if config.get("authorized") is not True or config.get("split") != split:
        raise RuntimeError("Authorized official scorer configuration required for this split")
    required = ["scorer_id","scorer_version","authorization_evidence_sha256","questions_sha256"]
    if any(not config.get(k) for k in required) or config["questions_sha256"] != question_hash:
        raise RuntimeError("Official scorer identity/version/dataset binding missing")
    if config.get("mode") != "official_local_gold":
        raise RuntimeError("Remote scorer adapter requires published authorized interface documentation")
    path = Path(config["gold_path"])
    if file_sha(path) != config.get("gold_sha256"):
        raise RuntimeError("Official gold content hash mismatch")
    return index_unique(load_jsonl(path),"official evaluation gold")


def aggregate_scores(predictions, golds, total, errors=None):
    if set(predictions) != set(golds) or len(predictions) != total:
        raise ValueError("Complete prediction/gold ID sets required")
    correct=sum(exact_match(predictions[i],golds[i]) for i in golds)
    required=math.floor(98*total/100)+1
    return {"status":"PASSED" if correct>=required else "FAILED","total":total,"correct":correct,"incorrect":total-correct,
            "normalized_exact_match":correct/total,"required_correct":required,
            "error_categories":errors or {},"individual_feedback_exported":False}


def evaluate(split, split_root, cache_root, model_manifest, scorer_config, output):
    if sys.platform!="linux" or not Path('/kaggle/working').is_dir() or not os.environ.get('KAGGLE_KERNEL_RUN_TYPE'):
        raise RuntimeError("Actual model evaluation is permitted on Kaggle only")
    if split not in COUNTS:
        raise ValueError("Unknown independent evaluation split")
    root,output=Path(split_root),Path(output)
    questions=index_unique(load_jsonl(root/'questions.jsonl'),"evaluation")
    if len(questions)!=COUNTS[split]:
        raise ValueError("Evaluation question count mismatch")
    # Fail before loading a model or producing privacy-sensitive inference when scoring is unavailable.
    golds=require_official_scorer(scorer_config,split,file_sha(root/'questions.jsonl'))
    if set(golds)!=set(questions):
        raise ValueError("Official evaluation gold IDs differ")
    from .model_artifacts import load_frozen_model
    from .training import Generator
    model,tokenizer=load_frozen_model(model_manifest)
    generator=Generator(model,tokenizer,max_tokens=1200,max_input_tokens=16384)
    predictions={};errors={};success=0
    for identifier,q in sorted(questions.items()):
        schema=(Path(cache_root)/split/(q['business_id']+'.schema.txt')).read_text(encoding='utf-8')
        with Sandbox(cache_root,split,q['business_id'],timeout=25) as sandbox:
            prediction,attempts=solve(q,build_messages(q,root,schema),generator,sandbox,max_repairs=3)
        predictions[identifier]=prediction
        ok=prediction.get('type')!='abstain';success+=ok
        if not ok:errors['execution_unresolved']=errors.get('execution_unresolved',0)+1
    aggregate=aggregate_scores(predictions,golds,COUNTS[split],errors)
    aggregate.update({'split':split,'inference_environment':'Kaggle','official_scorer_authorized':True,
                      'scorer_id':scorer_config['scorer_id'],'scorer_version':scorer_config['scorer_version'],
                      'dataset_sha256':file_sha(root/'questions.jsonl'),'model_sha256':model_manifest['model_sha256'],
                      'execution_success_rate':success/len(questions),'official_exact_match':None,
                      'official_exact_match_note':'Local normalization comparator; official protocol must attest equivalence before release.',
                      'timestamp_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
                      'inference_evidence_sha256':sha(canonical(predictions))})
    # Per-question attempts and golds are never written to exported artifacts.
    dump_json(output,aggregate)
    return aggregate
