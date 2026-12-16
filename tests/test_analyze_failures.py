"""Offline unit tests for role-level failure analysis."""
import pytest
from scripts import analyze_failures as f


def row(reason='stop', correct=True, predicted='yes', usage=50):
    return {'id':'q1','repeat':0,'correct':correct,'predicted':predicted,'calls':1,
            'cut_off_calls':int(reason=='length'),'total_tokens':None if usage is None else usage+20,
            'completion_tokens':usage,'trace':[{'role':'solver','finish_reason':reason,
            'max_tokens':100,'completion_tokens':usage,'prompt_tokens':20}]}


def test_strata_and_roles():
    rows=[row(),row('length',False,None,100),row('stop',False,'no'),row(None,False,None)]
    roles,strata,detail=f.run_metrics('math','cot',rows,100)
    assert roles[0]['truncated_calls']==1
    assert roles[0]['truncation_rate_known']==pytest.approx(1/3)
    assert roles[0]['unknown_finish_reasons']==1
    assert strata[0]['missing_answers']==1 and strata[0]['accuracy']==0
    assert strata[1]['accuracy']==.5 and strata[1]['incorrect_answers']==1
    assert strata[2]['runs']==1
    assert len(detail)==4


def test_missing_usage_not_zero():
    roles,_,_=f.run_metrics('math','cot',[row(usage=None)],100)
    assert roles[0]['mean_used_completion_tokens'] is None
    assert roles[0]['mean_budget_utilization'] is None
    assert roles[0]['calls_with_known_utilization']==0


def test_invalid_trace_rejected():
    r=row('length'); r['cut_off_calls']=0
    with pytest.raises(ValueError,match='truncation count'):
        f.validate_trace(r)


def test_utilization_and_empty_strata():
    roles,strata,detail=f.run_metrics('math','cot',[row(usage=110)],100)
    assert roles[0]['mean_budget_utilization']==1.1
    assert roles[0]['calls_over_reported_budget']==1
    assert strata[0]['accuracy'] is None
    assert detail[0]['allocated_sum']==100


def test_snapshot_hash_mismatch():
    cov={'complete_batches':1,'included_observations':300,'dataset_sha256':'a','plan_sha256':'b',
         'batches':[{'included':True,'jobs':[{'path':'x','sha256':'c'}]}]}
    f.verify_snapshot(cov,cov)
    other={**cov,'batches':[{'included':True,'jobs':[{'path':'x','sha256':'d'}]}]}
    with pytest.raises(ValueError,match='hashes'):
        f.verify_snapshot(cov,other)


def test_outputs(tmp_path,monkeypatch):
    cov={'complete_batches':1,'included_observations':1}
    plan={'tasks':{'math':{'budgets':{'cot':100}}}}
    monkeypatch.setattr(f.primary,'load_campaign',lambda *args:(plan,{('math','cot'):[{'runs':[row()]}]},cov))
    source=tmp_path/'source'; source.mkdir(); out=tmp_path/'analysis'
    f.analyze(source,out)
    for name in ('role_summary.csv','failure_strata.csv','execution_failures.csv','FAILURE_FINDINGS.md','evaluation_coverage.json'):
        assert (out/name).stat().st_size>0
