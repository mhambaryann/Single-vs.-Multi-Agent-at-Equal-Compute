"""Read-only analysis of the frozen held-out campaign (no model calls).
Run from the analysis worktree with --source pointing to results/finalization
in the original worktree. Use a NEW --out directory for each snapshot.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from collections import defaultdict
import itertools
import math

import numpy as np

TASKS = ('math', 'hotpotqa')
SINGLE = ('cot', 'self_consistency', 'best_of_n')
MULTI = ('debate', 'orchestrator', 'critic_refiner')
METHODS = SINGLE + MULTI
LABELS = dict(zip(METHODS, ('CoT', 'Self-consistency', 'Best-of-N', 'Debate', 'Orchestrator', 'Critic-refiner')))
N_BOOT = 10000
SEED = 0
CONFIG_KEYS = {'cot': (), 'self_consistency': ('k',), 'best_of_n': ('k','verifier_share'),
               'debate': ('rounds',), 'orchestrator': ('workers','concurrency'), 'critic_refiner': ('strictness',)}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def item_digest(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True, ensure_ascii=False, default=str).encode('utf-8')).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_campaign(source, max_batches=6):
    """Validate all saved jobs; only a contiguous fully balanced prefix enters analysis."""
    manifest_path = source / 'dataset_manifest.json'
    plan = read_json(source / 'heldout_plan.json')
    manifest = read_json(manifest_path)
    require(digest(manifest_path) == plan['dataset_sha256'], 'Dataset manifest changed')
    require(digest(source / 'calibration_summary.csv') == plan['calibration_sha256'], 'Calibration CSV changed')
    require(plan['batch_size'] == 5 and plan['repeats'] == 5, 'Unexpected batch or repeat count')
    require(plan['seed'] == manifest['seed'], 'Seed mismatch')
    for task in TASKS:
        group = manifest['tasks'][task]
        ids = [i['id'] for i in group['evaluation']]
        require(len(ids) == len(set(ids)) == 30, f'Invalid held-out IDs: {task}')
        require(not set(ids) & ({i['id'] for i in group['calibration']} | set(group['excluded_ids'])), f'Dataset overlap: {task}')
    coverage = []
    groups = defaultdict(list)
    complete = 0
    prefix_open = True
    commits, providers = set(), set()
    for b in range(1, max_batches + 1):
        batch_jobs = []
        status = {'batch': b, 'observations': 0, 'finished_jobs': 0, 'jobs': []}
        for task, method in itertools.product(TASKS, METHODS):
            folder = source / 'heldout' / f'batch_{b:02d}' / task / method
            paths = sorted(folder.glob('*.json'))
            require(len(paths) <= 1, f'Multiple checkpoints: {folder}')
            job = {'task': task, 'method': method, 'rows': 0, 'finished': False}
            status['jobs'].append(job)
            if not paths:
                continue
            # Atomic checkpoint replacement means this read is a consistent single-file snapshot.
            raw = paths[0].read_bytes()
            data = json.loads(raw)
            s, rows = data['summary'], data['runs']
            items = manifest['tasks'][task]['evaluation'][(b-1)*5:b*5]
            budget = plan['tasks'][task]['budgets'][method]
            expected = [(i['id'], r) for i in items for r in range(5)]
            config = {k: plan['options'][k] for k in CONFIG_KEYS[method]}
            if method in MULTI and plan['options'].get('role_models'):
                config['role_models'] = plan['options']['role_models']
            fields = {'task': task, 'method': method, 'config': config,
                      'task_options': manifest['tasks'][task]['task_options'],
                      'completion_budget': budget, 'temperature': plan['temperature'],
                      'model_override': plan['model'], 'resolved_model': plan['model'],
                      'seed': plan['seed'], 'offset': (b-1)*5, 'n_items': 5, 'repeats': 5,
                      'items_sha256': item_digest(items),
                      'sample_namespace': f'heldout-v1/{task}/{method}/b{budget}'}
            for key, val in fields.items():
                require(s.get(key) == val, f'{paths[0].name}: mismatch in {key}')
            require(s.get('runs') == len(rows) <= 25, f'Invalid row count: {paths[0]}')
            require([(r['id'], r['repeat']) for r in rows] == expected[:len(rows)], f'Invalid repeat sequence: {paths[0]}')
            require(not s['finished'] or len(rows) == 25, f'Finished job is incomplete: {paths[0]}')
            gold = {i['id']: i['gold'] for i in items}
            for r in rows:
                require(r['gold'] == gold[r['id']], 'Reference answer mismatch')
                require(r['correct'] in (True, False), 'Invalid correctness')
                require('predicted' in r, 'Missing predicted field')
                for k in ('calls','cached_calls','cut_off_calls','wall_seconds'):
                    require(isinstance(r[k], (int,float)) and math.isfinite(r[k]) and r[k]>=0, f'Invalid {k}')
                require(r['cached_calls'] <= r['calls'] and r['cut_off_calls'] <= r['calls'], 'Invalid call accounting')
                if task == 'hotpotqa':
                    require(0 <= r['f1'] <= 1, 'Invalid F1')
                for k in ('prompt_tokens','completion_tokens','total_tokens'):
                    require(r[k] is None or (isinstance(r[k], (int,float)) and math.isfinite(r[k]) and r[k]>=0), f'Invalid {k}')
            commits.add(s['git_commit']); providers.add(s['provider_fingerprint'])
            job.update(rows=len(rows), finished=bool(s['finished']), path=str(paths[0].relative_to(source)), sha256=hashlib.sha256(raw).hexdigest())
            status['observations'] += len(rows)
            status['finished_jobs'] += int(s['finished'])
            batch_jobs.append((task,method,data))
        status['included'] = prefix_open and status['finished_jobs'] == 12
        if status['included']:
            complete += 1
            for t,m,d in batch_jobs:
                groups[t,m].append(d)
        else:
            prefix_open = False
        coverage.append(status)
    require(len(commits)<=1 and len(providers)<=1, 'Mixed commit or provider in campaign')
    return plan, groups, {'complete_batches': complete, 'included_questions': complete*10,
                          'included_observations': complete*300, 'saved_observations_in_scan':sum(b['observations'] for b in coverage),
                          'git_commits': sorted(str(x) for x in commits), 'batches': coverage,
                          'dataset_sha256': plan['dataset_sha256'], 'plan_sha256': digest(source/'heldout_plan.json')}


def item_means(rows, field):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['id']].append(row[field])
    return {k: float(np.mean(v)) for k,v in grouped.items() if all(x is not None for x in v)}


def bootstrap(values, n_boot=N_BOOT):
    a = np.asarray(list(values), dtype=float)
    if not len(a):
        return None, None, None
    picks = np.random.default_rng(SEED).integers(0,len(a),size=(n_boot,len(a)))
    low,high = np.percentile(a[picks].mean(axis=1),[2.5,97.5])
    return float(a.mean()),float(low),float(high)


def summarize(task,method,files,plan):
    rows = [r for d in files for r in d['runs']]
    n=len(rows); items=len({r['id'] for r in rows})
    a,lo,hi=bootstrap(item_means(rows,'correct').values())
    f,fl,fh=bootstrap(item_means(rows,'f1').values()) if task=='hotpotqa' else (None,None,None)
    missing=sum(r['total_tokens'] is None for r in rows)
    # No silent zero imputation or changing the matching sample.
    tok,tl,th=bootstrap(item_means(rows,'total_tokens').values()) if not missing else (None,None,None)
    calls=sum(r['calls'] for r in rows); cut=sum(r['cut_off_calls'] for r in rows)
    noanswer=sum(r['predicted'] is None for r in rows)
    cutruns=sum(r['cut_off_calls']>0 for r in rows)
    def total(k):
        return sum(r[k] for r in rows) if all(r[k] is not None for r in rows) else None
    return {'task':task,'method':method,'family':'single' if method in SINGLE else 'multi',
            'budget':plan['tasks'][task]['budgets'][method], 'model':plan['model'],'temperature':plan['temperature'],
            'items':items,'runs':n,'correct':sum(r['correct'] for r in rows),
            'accuracy':a,'accuracy_low':lo,'accuracy_high':hi,'f1':f,'f1_low':fl,'f1_high':fh,
            'mean_total_tokens':tok,'tokens_low':tl,'tokens_high':th,'missing_token_counts':missing,
            'prompt_tokens':total('prompt_tokens'),'completion_tokens':total('completion_tokens'),'total_tokens':total('total_tokens'),
            'calls':calls,'cached_calls':sum(r['cached_calls'] for r in rows),'calls_per_run':calls/n,
            'wall_clock_seconds':sum(d['summary']['wall_clock_seconds'] for d in files),
            'mean_run_seconds':sum(r['wall_seconds'] for r in rows)/n,
            'cut_off_calls':cut,'cut_off_call_rate':cut/calls if calls else None,
            'truncated_runs':cutruns,'truncated_run_rate':cutruns/n,'no_answer_runs':noanswer,'no_answer_rate':noanswer/n,
            'truncated_and_missing':sum(r['cut_off_calls']>0 and r['predicted'] is None for r in rows),
            'truncated_and_wrong':sum(r['cut_off_calls']>0 and not r['correct'] for r in rows)}


def compare(task,single,multi,groups,summary,plan):
    a,b=([r for d in groups[task,m] for r in d['runs']] for m in (single,multi))
    x,y=(item_means(rows,'correct') for rows in (a,b))
    require(x.keys()==y.keys(), 'Unpaired items')
    ids=sorted(x)
    delta,lo,hi=bootstrap(y[i]-x[i] for i in ids)
    f,fl,fh=(None,None,None)
    if task=='hotpotqa':
        fx,fy=(item_means(rows,'f1') for rows in (a,b))
        f,fl,fh=bootstrap(fy[i]-fx[i] for i in ids)
    sa,sb=summary[task,single],summary[task,multi]
    ta,tb=sa['mean_total_tokens'],sb['mean_total_tokens']
    gap=abs(tb-ta)/ta if ta is not None and tb is not None and ta>0 else None
    cg=next(p['relative_gap'] for p in plan['tasks'][task]['calibration_pairs'] if p['single']==single and p['multi']==multi)
    tol=plan['tolerance']
    return {'task':task,'single':single,'multi':multi,'items':len(ids),'runs_per_method':len(a),
            'single_budget':sa['budget'],'multi_budget':sb['budget'],
            'single_mean_tokens':ta,'multi_mean_tokens':tb,'calibration_gap':cg,'actual_gap':gap,
            'calibration_matched':cg<=tol,'actual_matched':gap<=tol if gap is not None else None,
            'confirmed_calibration_match':cg<=tol and gap<=tol if gap is not None else None,
            'accuracy_difference_pp':100*delta,'accuracy_low_pp':100*lo,'accuracy_high_pp':100*hi,
            'f1_difference':f,'f1_low':fl,'f1_high':fh,
            'interpretation':'CI excludes zero (unadjusted)' if lo>0 or hi<0 else 'CI includes zero'}


def csv_write(path,rows):
    if not rows: return
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def plots(out, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for task in TASKS:
        rs=[summary[task,m] for m in METHODS]
        for metric in (('accuracy','f1') if task=='hotpotqa' else ('accuracy',)):
            fig,ax=plt.subplots(figsize=(8,5))
            for r in rs:
                x=r['mean_total_tokens']; y=100*r[metric]
                if x is None: continue
                ax.errorbar(x,y,xerr=[[max(0,x-r['tokens_low'])],[max(0,r['tokens_high']-x)]],
                            yerr=[[max(0,y-100*r[metric+'_low'])],[max(0,100*r[metric+'_high']-y)]],
                            fmt='o' if r['family']=='single' else 's',capsize=3,label=LABELS[r['method']])
            ax.set(xlabel='Mean total tokens / execution',ylabel=metric.upper()+' (%)',ylim=(-3,103),title=f'{task}: {rs[0]["items"]} questions × 5 executions (95% item bootstrap CI)')
            ax.grid(alpha=.2); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out/f'{metric}_vs_tokens_{task}.png',dpi=180); plt.close(fig)
    for field,filename,ylabel in [('accuracy','accuracy_confidence_intervals','Accuracy (%)'),('truncated_run_rate','truncation_by_architecture','Executions with truncation (%)')]:
        fig,ax=plt.subplots(figsize=(9,5)); x=np.arange(6)
        for i,t in enumerate(TASKS):
            rs=[summary[t,m] for m in METHODS]; vals=np.array([100*r[field] for r in rs]); err=None
            if field=='accuracy': err=np.maximum(0,[vals-np.array([100*r['accuracy_low'] for r in rs]),np.array([100*r['accuracy_high'] for r in rs])-vals])
            ax.bar(x+(i-.5)*.36,vals,.36,yerr=err,capsize=3,label=t)
        ax.set_xticks(x, [LABELS[m] for m in METHODS], rotation=20,ha='right'); ax.set(ylabel=ylabel,ylim=(0,105)); ax.legend(); fig.tight_layout(); fig.savefig(out/(filename+'.png'),dpi=180); plt.close(fig)


def write_report(out,cov,summary,pairs):
    lines=['# Held-out evaluation snapshot','',f"Complete batches: {cov['complete_batches']}/6; unique questions: {cov['included_questions']}; observations: {cov['included_observations']}.",
           '', 'Five executions per question per method; only the complete balanced prefix is included. Historical and calibration results are excluded.',
           '95% percentile bootstrap intervals (10,000 resamples, seed 0) resample questions, keeping their repeats together. Pairwise intervals are unadjusted for multiple comparisons. Small question counts limit inference.',
           'Token matching is based on realized mean total tokens (prompt + completion), relative to the single-agent baseline. Tokens are a compute proxy, not measured FLOPs. Calibration-selected pairs are distinguished from exploratory matches.', '',
           '| Task | Method | Budget | Accuracy [95% CI] | F1 | Mean tokens | Calls | Truncated runs | Missing answers | Job wall time (s) |',
           '|---|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in summary.values():
        fmt=lambda v: 'NA' if v is None else f'{v:,.0f}'
        lines.append(f"| {r['task']} | {r['method']} | {r['budget']} | {r['accuracy']:.1%} [{r['accuracy_low']:.1%}, {r['accuracy_high']:.1%}] | {r['f1'] if r['f1'] is not None else 'NA'} | {fmt(r['mean_total_tokens'])} | {r['calls']} | {r['truncated_runs']}/{r['runs']} | {r['no_answer_runs']} | {r['wall_clock_seconds']:.1f} |")
    lines += ['', '## Paired comparisons (multi minus single)', '', '| Task | Single | Multi | Calibration gap | Actual gap | Accuracy difference (pp) [95% CI] |', '|---|---|---|---:|---:|---|']
    for p in pairs:
        gap='NA' if p['actual_gap'] is None else f"{p['actual_gap']:.1%}"
        lines.append(f"| {p['task']} | {p['single']} | {p['multi']} | {p['calibration_gap']:.1%} | {gap} | {p['accuracy_difference_pp']:+.1f} [{p['accuracy_low_pp']:+.1f}, {p['accuracy_high_pp']:+.1f}] |")
    lines += ['',f"Calibration-selected matches confirmed on held-out data: {sum(p['confirmed_calibration_match'] is True for p in pairs)}/{sum(p['calibration_matched'] for p in pairs)}.",
              f"All realized matches (including exploratory): {sum(p['actual_matched'] is True for p in pairs)}/{len(pairs)}.",
              'A confidence interval including zero is not evidence of equivalence. Truncation associations do not establish causation. Missing token counts disable matching for the affected method.',
              'See truncation_analysis.csv for aggregate failure counts and evaluation_coverage.json for the exact checkpoint hashes included. Job wall time is recorded accumulated runtime; it is not remote GPU time.']
    (out/'RESEARCH_FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def analyze(source,out,max_batches=6):
    source=source.resolve(); out=out.resolve()
    require(not out.is_relative_to(source),'Output must be outside the source results directory')
    require(not out.exists(),'Use a new output directory for each snapshot')
    plan,groups,cov=load_campaign(source,max_batches)
    out.mkdir(parents=True)
    (out/'evaluation_coverage.json').write_text(json.dumps(cov,indent=2)+'\n',encoding='utf-8')
    print(f"Saved observations in scan: {cov['saved_observations_in_scan']}; complete batches: {cov['complete_batches']}; included observations: {cov['included_observations']}")
    if not cov['complete_batches']:
        print('No complete balanced batch yet. Coverage saved; no primary statistics generated.'); return cov
    summary={(t,m):summarize(t,m,groups[t,m],plan) for t,m in itertools.product(TASKS,METHODS)}
    pairs=[compare(t,s,m,groups,summary,plan) for t,s,m in itertools.product(TASKS,SINGLE,MULTI)]
    csv_write(out/'method_summary.csv',list(summary.values()))
    csv_write(out/'paired_comparisons.csv',pairs)
    keys=('task','single','multi','single_budget','multi_budget','single_mean_tokens','multi_mean_tokens','calibration_gap','actual_gap','calibration_matched','actual_matched','confirmed_calibration_match')
    csv_write(out/'token_matching.csv',[{k:p[k] for k in keys} for p in pairs])
    keys=('task','method','items','runs','calls','cut_off_calls','cut_off_call_rate','truncated_runs','truncated_run_rate','no_answer_runs','no_answer_rate','truncated_and_missing','truncated_and_wrong')
    csv_write(out/'truncation_analysis.csv',[{k:r[k] for k in keys} for r in summary.values()])
    write_report(out,cov,summary,pairs); plots(out,summary)
    print(f'Analysis saved to {out}; 12 method summaries and 18 paired comparisons.')
    return cov


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--max-batches',type=int,choices=range(1,7),default=6)
    a=p.parse_args(); analyze(a.source,a.out,a.max_batches)


if __name__=='__main__': main()
