import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from datamate.compact_context import complete_schema,compact_rules
from datamate.evaluation import aggregate_scores,require_official_scorer
from datamate.lineage import recover_normalized_origins,require_recovered_lineage
from datamate.model_artifacts import restore_experiment,validate_checkpoint
from datamate.paths import allowlisted_path,reject_evaluation_path
from datamate.provenance import canonical,dump_json,dump_jsonl,file_sha,sha
from datamate.release import reserve_build


@pytest.mark.parametrize('split',['public_test','private_test','private_test_v2'])
@pytest.mark.parametrize('separator',['/','\\'])
def test_train_paths_reject_all_evaluation_splits(tmp_path,split,separator):
    path=str(tmp_path)+separator+split+separator+'questions.jsonl'
    with pytest.raises(PermissionError):reject_evaluation_path(path)


def test_path_policy_denies_renamed_unallowlisted_data(tmp_path):
    allowed=tmp_path/'train';allowed.mkdir()
    forbidden=tmp_path/'renamed';forbidden.mkdir()
    p=forbidden/'labels.txt';p.write_text('synthetic')
    with pytest.raises(PermissionError,match='allowlist'):allowlisted_path(p,[allowed])


def test_compact_schema_keeps_every_column_and_month():
    text='FILES:\n# Synthetic\n## Rules\nPreserve returned orders.\nSQL SCHEMA (normalized identifiers; samples are not full tables):\nTABLES "shop_01_2025", "shop_02_2025", "shop_03_2025"\nCOLUMNS ["id","amount","date"]\nshop_01_2025 SAMPLE2 [["one",1,"2025-01-01"]]'
    compact=complete_schema(text)
    assert all(x in compact for x in ['01_2025','02_2025','03_2025','id,amount,date','Preserve returned orders.'])
    assert 'SAMPLE2' not in compact


def test_rules_compaction_retains_negative_and_exception_text():
    text='## Rules\n| Rule | Definition |\n|---|---|\n| **Revenue** | Exclude the entire partially returned order; shipping counts. |\n| **Debt** | Returned orders still count; exclude COD. |\n| percent | JSON number | 12.4 | "12.4%" |'
    got=compact_rules(text)
    for expected in ['Exclude the entire partially returned order','shipping counts','Returned orders still count','exclude COD','percent : JSON number']:
        assert expected in got


def test_deterministic_normalizer_lineage_is_exact_and_hash_bound(tmp_path):
    q={'id':'synthetic_train','business_id':'fixture','as_of_date':'2025-01-03','question':'How much pls?'}
    row={'id':q['id'],'business_id':'fixture','messages':[{'role':'user','content':'fixture 20250103\nC\u00e2u h\u1ecfi: How much please?\n\nReturn SQL'},{'role':'assistant','content':'SELECT SUM(amount) FROM orders'}]}
    path=tmp_path/'origin.jsonl';dump_jsonl(path,[row])
    origins,rejected=recover_normalized_origins(path,{q['id']:q},lambda x:x.replace('pls','please'),'a'*64)
    assert not rejected
    proof=require_recovered_lineage(q['id'],"result=sql_answer('SELECT SUM(amount) FROM orders','number')",origins)
    assert proof['original_train_question_sha256']==sha(canonical(q))
    with pytest.raises(ValueError):require_recovered_lineage(q['id'],"result=sql_answer('SELECT 6 FROM orders','number')",origins)
    origins,rejected=recover_normalized_origins(path,{q['id']:q},lambda x:x,'a'*64)
    assert not origins and len(rejected)==1


@pytest.mark.parametrize('split',['public_test','private_test','private_test_v2'])
def test_evaluation_requires_authorized_scorer_before_inference(split):
    with pytest.raises(RuntimeError,match='Authorized official scorer'):
        require_official_scorer({},split,'a'*64)


@pytest.mark.parametrize('total,fail,passed',[(1000,980,981),(500,490,491)])
def test_evaluation_exact_integer_boundaries(total,fail,passed):
    gold={str(i):{'type':'number','answer':1} for i in range(total)}
    pred={str(i):{'type':'number','answer':1 if i<fail else 0} for i in range(total)}
    assert aggregate_scores(pred,gold,total)['status']=='FAILED'
    pred[str(fail)]={'type':'number','answer':1}
    result=aggregate_scores(pred,gold,total)
    assert result['status']=='PASSED' and result['correct']==passed and result['individual_feedback_exported'] is False


def test_checkpoint_restoration_requires_same_source_and_dataset(tmp_path):
    dump_json(tmp_path/'experiment_identity.json',{'source_sha':'a'*40,'artifact_sha':'b'*64})
    dump_json(tmp_path/'trainer_state.json',{'global_step':12})
    assert restore_experiment(tmp_path,'a'*40,'b'*64)['global_step']==12
    with pytest.raises(ValueError):restore_experiment(tmp_path,'c'*40,'b'*64)


def test_checkpoint_hash_corruption_rejected(tmp_path):
    dump_json(tmp_path/'adapter_config.json',{})
    (tmp_path/'adapter_model.safetensors').write_bytes(b'synthetic test content')
    hashes={p.name:file_sha(p) for p in tmp_path.iterdir()}
    assert validate_checkpoint(tmp_path,hashes)==tmp_path
    (tmp_path/'adapter_model.safetensors').write_bytes(b'changed')
    with pytest.raises(ValueError):validate_checkpoint(tmp_path,hashes)


def test_one_time_build_is_reserved_atomically_even_before_build(tmp_path):
    from test_train_only import accepted_manifest
    freeze={'status':'PASSED','model_sha256':'a'*64};dump_json(tmp_path/'freeze.json',freeze)
    accepted=accepted_manifest();accepted['freeze_manifest_sha256']=file_sha(tmp_path/'freeze.json');dump_json(tmp_path/'accept.json',accepted)
    digest=file_sha(tmp_path/'accept.json')
    reserve_build(tmp_path/'accept.json',tmp_path/'freeze.json',tmp_path/'ledger.json',digest)
    with pytest.raises(RuntimeError,match='already reserved'):reserve_build(tmp_path/'accept.json',tmp_path/'freeze.json',tmp_path/'ledger.json',digest)


def test_one_time_build_never_reserved_for_missing_scores(tmp_path):
    dump_json(tmp_path/'accept.json',{'docker_build_count':0,'maximum_docker_builds':1,'frozen_model_sha256':None})
    with pytest.raises(ValueError):reserve_build(tmp_path/'accept.json',tmp_path/'freeze.json',tmp_path/'ledger.json',file_sha(tmp_path/'accept.json'))
    assert not (tmp_path/'ledger.json').exists()


def test_api_permission_denied_reports_no_reflected_secret(monkeypatch):
    from datamate.api_agent import ApiBlocked,ExternalTrainAgent
    monkeypatch.setenv('OPENAI_API_KEY','synthetic-private-value')
    agent=ExternalTrainAgent.__new__(ExternalTrainAgent);agent.model='synthetic';agent.provider='configured'
    agent.request_log=[];agent._request_lock=__import__('threading').Lock();agent._next_request_at=0.0
    class Response:
        status_code=403
        text='synthetic-private-value'
    class Session:
        def post(self,*a,**kw):return Response()
    agent.session=Session()
    with pytest.raises(ApiBlocked,match='HTTP 403') as exc:agent._request([])
    assert 'synthetic-private-value' not in str(exc.value)
