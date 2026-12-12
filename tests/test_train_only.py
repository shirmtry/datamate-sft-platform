import copy
import json
from pathlib import Path

import pytest

from datamate.api_agent import ApiBlocked, ExternalTrainAgent
from datamate.gates import inspect_inputs, release_gate, training_gate
from datamate.provenance import (POLICY, TrainAllowlist, canonical, development_split,
                                 dump_json, file_sha, index_unique, load_jsonl, sha)


@pytest.fixture
def official():
    q = {"id": "synthetic_train_1", "business_id": "biz_fixture", "as_of_date": "2025-01-03", "question": "Total?"}
    g = {"id": q["id"], "type": "number", "answer": 6}
    entry = {"id": q["id"], "partition": "train", "question_sha256": sha(canonical(q)), "gold_sha256": sha(canonical(g))}
    manifest = {"policy": POLICY, "source_split": "train", "records": [entry], "cache_files": {"train/biz_fixture.sqlite": "synthetic-cache-hash"}}
    allow = TrainAllowlist(manifest, [q], [g])
    code = "result = sql_answer('SELECT SUM(amount) FROM lines', 'number')"
    event = {"id": q["id"], "source_split": "train", "candidate_sha256": sha(q["id"]+code), "program_sha256": sha(code),
             "question_sha256": entry["question_sha256"], "gold_sha256": entry["gold_sha256"],
             "cache_sha256": "synthetic-cache-hash", "outcome": {"ok": True, "answer": {"type": "number", "answer": 6}}, "matched_official_train_gold": True}
    row = {**q, "expected": g, "source_split": "train", "program_sha256": sha(code),
           "messages": [{"role":"system","content":"Calculate"}, {"role":"user","content":"2025-01-03 Total?"}, {"role":"assistant","content":code}],
           "provenance": {"question_sha256":entry["question_sha256"], "gold_sha256":entry["gold_sha256"], "verification":"external_api_fresh_sandbox_execution"}}
    return allow, row, {event["candidate_sha256"]: event}


@pytest.mark.parametrize("split", ["public_test", "private_test", "private_test_v2"])
def test_inject_each_evaluation_id_into_sft_is_rejected(official, split):
    allow, row, journal = official
    row["id"] = "synthetic_" + split + "_1"
    with pytest.raises(ValueError, match="outside original TRAIN allowlist"):
        allow.validate_sft(row, journal)


@pytest.mark.parametrize("split", ["public_test", "private_test", "private_test_v2"])
def test_spoof_train_id_with_evaluation_split_is_rejected(official, split):
    allow, row, journal = official
    row["source_split"] = split
    with pytest.raises(ValueError, match="Evaluation split forbidden"):
        allow.validate_sft(row, journal)


@pytest.mark.parametrize("split", ["public_test", "private_test", "private_test_v2"])
def test_external_api_rejects_test_ids_before_transport(official, split):
    allow, row, journal = official
    agent = ExternalTrainAgent.__new__(ExternalTrainAgent)
    agent.allow = allow
    agent.transport = lambda *_: pytest.fail("Test data reached external API")
    with pytest.raises(ValueError, match="outside original TRAIN allowlist"):
        agent.generate("synthetic_" + split + "_1")


def test_api_rejects_heldout_development_before_transport(official):
    allow, row, journal = official
    allow.entries[row["id"]]["partition"] = "development"
    agent = ExternalTrainAgent.__new__(ExternalTrainAgent)
    agent.allow = allow
    agent.transport = lambda *_: pytest.fail("Development data reached external API")
    with pytest.raises(ValueError, match="held-out"):
        agent.generate(row["id"])


@pytest.mark.parametrize("answer,accepted", [(6,True),(999,False)])
@pytest.mark.parametrize("language", ["sql","python"])
def test_api_candidate_requires_real_sandbox_and_gold(official,tmp_path,answer,accepted,language):
    import sqlite3
    allow,row,journal=official
    cache=tmp_path/"cache/train";cache.mkdir(parents=True)
    with sqlite3.connect(cache/"biz_fixture.sqlite") as con:
        con.executescript("CREATE TABLE lines(amount INTEGER);INSERT INTO lines VALUES(1),(2),(3);")
    allow.manifest["cache_files"]["train/biz_fixture.sqlite"]=file_sha(cache/"biz_fixture.sqlite")
    (cache/"biz_fixture.schema.txt").write_text('TABLE lines (amount INTEGER)',encoding="utf-8")
    source=tmp_path/"source";source.mkdir()
    (source/"calendar.csv").write_text("date,weekday,lunar_day,lunar_month,lunar_year,lunar_leap,holiday\n2025-01-03,5,4,12,2024,false,\n",encoding="utf-8")
    (source/"rulebook.md").write_text("Synthetic summation rules.",encoding="utf-8")
    agent=ExternalTrainAgent.__new__(ExternalTrainAgent);agent.allow=allow;agent.root=tmp_path;agent.model="synthetic-model"
    code="SELECT SUM(amount) FROM lines" if answer==6 else "SELECT SUM(amount)+993 FROM lines"
    if language=="python":code=f"result=sql_answer({code!r},'number')"
    agent.transport=lambda messages:(code,{"http_status":200,"model":"synthetic-model"})
    class Tokenizer:
        def encode(self,text):
            class Encoded:ids=[1,2,3]
            return Encoded()
    agent.tokenizer=Tokenizer()
    event,sft,rejection=agent.generate(row["id"])
    assert event["outcome"]["ok"]
    assert event["sandbox"]["pid"]!=__import__('os').getpid()
    assert bool(sft)==accepted
    assert event["matched_official_train_gold"]==accepted
    assert bool(rejection)!=accepted


def test_api_quota_error_redacts_reflected_credentials(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY","synthetic-private-credential-value")
    monkeypatch.setenv("OPENAI_BASE_URL","https://synthetic.invalid/v1")
    monkeypatch.setattr("datamate.api_agent.time.sleep", lambda _seconds: None)
    agent=ExternalTrainAgent.__new__(ExternalTrainAgent);agent.model="synthetic-model"
    agent.request_log=[];agent._request_lock=__import__('threading').Lock();agent._next_request_at=0.0
    class Response:
        status_code=429
        text="synthetic-private-credential-value"
    class Session:
        def post(self,*args,**kwargs):return Response()
    agent.session=Session()
    with pytest.raises(ApiBlocked,match="HTTP 429") as result:agent._request([])
    assert "credential" not in str(result.value)


@pytest.mark.parametrize("mutation", ["gold", "question", "program", "journal", "failed_execution", "wrong_answer", "cache"])
def test_sft_rejects_missing_or_tampered_provenance(official, mutation):
    allow, row, journal = official
    event = next(iter(journal.values()))
    if mutation == "gold": row["expected"] = {"id":row["id"], "type":"number", "answer":999}
    if mutation == "question": row["question"] = "Different question"
    if mutation == "program": row["messages"][-1]["content"] += "\nresult = {}"
    if mutation == "journal": journal.clear()
    if mutation == "failed_execution": event["outcome"]["ok"] = False
    if mutation == "wrong_answer": event["outcome"]["answer"]["answer"] = 999
    if mutation == "cache": event["cache_sha256"] = "different"
    with pytest.raises(ValueError): allow.validate_sft(row, journal)


def test_valid_synthetic_sft(official):
    allow, row, journal = official
    assert allow.validate_sft(row, journal)


def test_split_is_deterministic_and_groups_duplicates():
    rows = [{"id":f"synthetic_{i}", "question":f"Question {i}", "business_id":"fixture", "as_of_date":"2025-01-01"} for i in range(30)]
    rows.append({**rows[0], "id":"synthetic_duplicate", "question":" QUESTION   0 "})
    a = development_split(index_unique(rows, "synthetic"))
    b = development_split(index_unique(list(reversed(rows)), "synthetic"))
    assert a == b
    assert not set(a["train_ids"]) & set(a["development_ids"])
    assert ("synthetic_0" in a["train_ids"]) == ("synthetic_duplicate" in a["train_ids"])


@pytest.mark.parametrize("payload", ['{"id":"x"}\n\n', 'not-json\n', '{"id":"x","n":NaN}\n', '[]\n'])
def test_invalid_jsonl_rejected(tmp_path, payload):
    p = tmp_path / "synthetic.jsonl"; p.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError): load_jsonl(p)


def test_duplicate_id_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        index_unique([{"id":"x"},{"id":"x"}], "fixture")


@pytest.mark.parametrize("split", ["public_test", "private_test", "private_test_v2"])
def test_kaggle_mount_with_evaluation_folder_rejected(tmp_path, split):
    data = tmp_path / "private-train"
    data.mkdir(); dump_json(data / "artifact_hashes.json", {"files":{}})
    (tmp_path / split).mkdir()
    with pytest.raises(ValueError, match="Evaluation folders"):
        inspect_inputs(tmp_path, data)


def test_training_denied_outside_kaggle(tmp_path):
    with pytest.raises(RuntimeError, match="Kaggle only"):
        training_gate(tmp_path, tmp_path / "authorization.json")


def accepted_manifest():
    return {"docker_build_count":0,"maximum_docker_builds":1,"frozen_model_sha256":"a"*64,
            "scores":{s:{"official_scorer_authorized":True,"inference_environment":"Kaggle","model_sha256":"a"*64,
                          "correct":minimum,"total":total,"inference_evidence_sha256":"b"*64,"official_score_evidence_sha256":"c"*64}
                      for s,minimum,total in [("public_test",981,1000),("private_test",491,500),("private_test_v2",491,500)]}}


@pytest.mark.parametrize("split", ["public_test", "private_test", "private_test_v2"])
def test_acceptance_cannot_average_away_a_failed_set(split):
    m=accepted_manifest();m["scores"][split]["correct"]-=1
    with pytest.raises(ValueError, match=split): release_gate(m)


@pytest.mark.parametrize("mutation", ["no_model", "no_score", "nonofficial", "different_model", "already_built"])
def test_docker_build_gate_rejects_incomplete_evidence(mutation):
    m=accepted_manifest()
    if mutation=="no_model":m["frozen_model_sha256"]=None
    if mutation=="no_score":m["scores"].pop("private_test_v2")
    if mutation=="nonofficial":m["scores"]["public_test"]["official_scorer_authorized"]=False
    if mutation=="different_model":m["scores"]["private_test"]["model_sha256"]="d"*64
    if mutation=="already_built":m["docker_build_count"]=1
    with pytest.raises(ValueError):release_gate(m)


def test_independent_acceptance_boundaries():
    assert release_gate(accepted_manifest())


def test_original_upstream_prompt_required_for_legacy_lineage(tmp_path):
    from datamate.preparation import original_legacy_index, require_original_lineage
    from datamate.provenance import dump_jsonl
    q={"id":"synthetic_train", "business_id":"biz_fixture", "as_of_date":"2025-01-03", "question":"Exact original question?"}
    p=tmp_path/"legacy.jsonl"
    base={"id":q["id"],"business_id":q["business_id"],"messages":[{"role":"user","content":"2025-01-03 Exact original question?"},{"role":"assistant","content":"SELECT SUM(amount) FROM lines"}]}
    dump_jsonl(p,[base]);index,rejected=original_legacy_index(p,{q['id']:q})
    assert not rejected
    assert require_original_lineage(q['id'],"result=sql_answer('SELECT SUM(amount) FROM lines','number')",index)
    with pytest.raises(ValueError,match="no exact original"):
        require_original_lineage(q['id'],"result=sql_answer('SELECT 6 FROM lines','number')",index)
    base['messages'][0]['content']='2025-01-03 A reworded question'
    dump_jsonl(p,[base]);index,rejected=original_legacy_index(p,{q['id']:q})
    assert len(rejected)==1
    with pytest.raises(ValueError,match="no exact original"):
        require_original_lineage(q['id'],"result=sql_answer('SELECT SUM(amount) FROM lines','number')",index)


def test_reconstructed_prompt_cannot_prove_legacy_source(official):
    allow,row,journal=official
    row['provenance']['verification']='fresh_independent_sandbox_execution'
    with pytest.raises(ValueError,match="upstream TRAIN prompt"):
        allow.validate_sft(row,journal)
