"""Offline tests for the held-out analyzer. No API access."""
import itertools
import json
import pytest

from scripts import analyze_heldout as a


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


@pytest.fixture
def campaign(tmp_path):
    source = tmp_path / 'source'; source.mkdir()
    manifest = {'seed': 0, 'tasks': {}}
    for task in a.TASKS:
        manifest['tasks'][task] = {'task_options': {'min_level': 3} if task=='math' else {},
            'evaluation': [{'id':f'{task}-{i}', 'gold':'yes'} for i in range(30)],
            'calibration': [{'id':f'{task}-cal-{i}'} for i in range(5)], 'excluded_ids': []}
    write(source/'dataset_manifest.json',manifest)
    (source/'calibration_summary.csv').write_text('synthetic calibration')
    plan = {'dataset_sha256':a.digest(source/'dataset_manifest.json'),
            'calibration_sha256':a.digest(source/'calibration_summary.csv'), 'batch_size':5,'repeats':5,
            'seed':0,'model':'test-model','temperature':.7,'tolerance':.1,
            'options':{'k':3,'verifier_share':.4,'rounds':1,'workers':2,'concurrency':1,'strictness':'standard'},
            'tasks':{t:{'budgets':{m:4000 if m in a.MULTI else 8000 for m in a.METHODS},
                       'calibration_pairs':[{'single':s,'multi':m,'relative_gap':.05} for s,m in itertools.product(a.SINGLE,a.MULTI)]} for t in a.TASKS}}
    write(source/'heldout_plan.json',plan)
    for task,method in itertools.product(a.TASKS,a.METHODS):
        items=manifest['tasks'][task]['evaluation'][:5]; budget=plan['tasks'][task]['budgets'][method]
        rows=[{'id':i['id'],'gold':i['gold'],'repeat':r,'correct':method in a.MULTI or r<2,
               'predicted':'yes','prompt_tokens':100,'completion_tokens':950 if method in a.MULTI else 900,
               'total_tokens':1050 if method in a.MULTI else 1000,'calls':2,'cached_calls':0,'cut_off_calls':0,
               'wall_seconds':1.,'f1':1.0} for i in items for r in range(5)]
        summary={'task':task,'method':method,'config':{k:plan['options'][k] for k in a.CONFIG_KEYS[method]},
                 'task_options':manifest['tasks'][task]['task_options'],'completion_budget':budget,
                 'temperature':.7,'model_override':'test-model','resolved_model':'test-model','seed':0,'offset':0,
                 'n_items':5,'repeats':5,'items_sha256':a.item_digest(items),
                 'sample_namespace':f'heldout-v1/{task}/{method}/b{budget}', 'runs':25,'finished':True,
                 'git_commit':'9879173','provider_fingerprint':'test','wall_clock_seconds':25.}
        write(source/'heldout'/'batch_01'/task/method/'run.json',{'summary':summary,'runs':rows})
    return source


def test_balanced_and_paired(campaign):
    plan,groups,cov=a.load_campaign(campaign)
    assert cov['complete_batches']==1 and cov['included_observations']==300
    summary={(t,m):a.summarize(t,m,groups[t,m],plan) for t,m in itertools.product(a.TASKS,a.METHODS)}
    p=a.compare('math','cot','debate',groups,summary,plan)
    assert p['accuracy_difference_pp']==pytest.approx(60)
    assert p['actual_gap']==pytest.approx(.05)
    assert p['confirmed_calibration_match']
    assert p['single_budget']!=p['multi_budget']


def test_partial_excluded(campaign):
    path=campaign/'heldout/batch_01/math/cot/run.json'
    d=a.read_json(path); d['runs'].pop(); d['summary'].update(finished=False,runs=24); write(path,d)
    _,groups,cov=a.load_campaign(campaign)
    assert not groups and cov['included_observations']==0 and cov['saved_observations_in_scan']==299


def test_invalid_repetition_rejected(campaign):
    path=campaign/'heldout/batch_01/math/cot/run.json'; d=a.read_json(path)
    d['runs'][1]['repeat']=0; write(path,d)
    with pytest.raises(ValueError,match='repeat sequence'): a.load_campaign(campaign)


def test_missing_tokens_not_zero(campaign):
    plan,groups,_=a.load_campaign(campaign); groups['math','cot'][0]['runs'][0]['total_tokens']=None
    r=a.summarize('math','cot',groups['math','cot'],plan)
    assert r['mean_total_tokens'] is None and r['missing_token_counts']==1


def test_question_cluster_bootstrap():
    rows=[{'id':'a','correct':True} for _ in range(5)]+[{'id':'b','correct':False} for _ in range(5)]
    assert a.bootstrap(a.item_means(rows,'correct').values())==(.5,0.,1.)


def test_full_output(campaign,tmp_path):
    out=tmp_path/'analysis'; a.analyze(campaign,out)
    assert (out/'accuracy_vs_tokens_math.png').stat().st_size>0
    assert len((out/'paired_comparisons.csv').read_text().splitlines())==19
    assert (out/'RESEARCH_FINDINGS.md').exists()
