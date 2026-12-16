"""Offline role-level failure analysis of the frozen held-out experiment.

Uses the same balanced prefix as analyze_heldout. Never calls the LLM.
Optionally pin the prefix and checkpoint hashes to an existing primary analysis.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from scripts import analyze_heldout as primary


def avg(values):
    values = list(values)
    return mean(values) if values else None


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def failure_kind(row):
    if row['correct']:
        return 'correct'
    return 'missing_answer' if row['predicted'] is None else 'incorrect_answer'


def validate_trace(row):
    trace = row['trace']
    primary.require(isinstance(trace, list) and len(trace) == row['calls'],
                    'Trace length does not match calls')
    for call in trace:
        primary.require(isinstance(call.get('role'), str) and bool(call['role']),
                        'Missing trace role')
        for key in ('max_tokens', 'completion_tokens', 'prompt_tokens'):
            val = call.get(key)
            primary.require(val is None or (isinstance(val, int) and val >= 0),
                            f'Invalid trace usage: {key}')
    primary.require(sum(c.get('finish_reason') == 'length' for c in trace)
                    == row['cut_off_calls'], 'Trace truncation count mismatch')
    return trace


def role_metrics(task, method, role, calls, budget):
    known = [c for c in calls if c.get('finish_reason') is not None]
    cut = sum(c.get('finish_reason') == 'length' for c in calls)
    valid = [c for c in calls if c.get('completion_tokens') is not None
             and (c.get('max_tokens') or 0) > 0]
    return {'task': task, 'method': method, 'budget': budget, 'role': role,
            'calls': len(calls), 'known_finish_reasons': len(known),
            'unknown_finish_reasons': len(calls)-len(known), 'truncated_calls': cut,
            'truncation_rate_known': rate(cut, len(known)),
            'mean_allocated_completion_tokens': avg(c['max_tokens'] for c in calls if c.get('max_tokens') is not None),
            'mean_used_completion_tokens': avg(c['completion_tokens'] for c in calls if c.get('completion_tokens') is not None),
            'mean_prompt_tokens': avg(c['prompt_tokens'] for c in calls if c.get('prompt_tokens') is not None),
            'calls_with_known_utilization': len(valid),
            'mean_budget_utilization': avg(c['completion_tokens']/c['max_tokens'] for c in valid),
            'calls_over_reported_budget': sum(c['completion_tokens'] > c['max_tokens'] for c in valid)}


def run_metrics(task, method, rows, budget):
    roles = defaultdict(list)
    outcomes = defaultdict(list)
    run_details = []
    for row in rows:
        trace = validate_trace(row)
        unknown = sum(c.get('finish_reason') is None for c in trace)
        stratum = ('truncated' if row['cut_off_calls'] else
                   'unknown' if unknown else 'not_truncated')
        outcomes[stratum].append(row)
        for c in trace:
            roles[c['role']].append(c)
        caps = [c.get('max_tokens') for c in trace]
        all_caps_known = bool(caps) and all(c is not None for c in caps)
        run_details.append({'task':task, 'method':method, 'budget':budget,
            'id':row['id'], 'repeat':row['repeat'], 'correct':bool(row['correct']),
            'outcome':failure_kind(row), 'truncation_status':stratum,
            'cut_off_calls':row['cut_off_calls'], 'unknown_finish_reasons':unknown,
            'calls':row['calls'], 'total_tokens':row['total_tokens'],
            'completion_tokens':row['completion_tokens'],
            'allocated_sum':sum(caps) if all_caps_known else None,
            'smallest_call_budget':min(caps) if all_caps_known else None,
            'largest_call_budget':max(caps) if all_caps_known else None})
    strata = []
    for name in ('truncated','not_truncated','unknown'):
        rr = outcomes[name]; n = len(rr)
        correct = sum(r['correct'] for r in rr)
        missing = sum(failure_kind(r)=='missing_answer' for r in rr)
        wrong = sum(failure_kind(r)=='incorrect_answer' for r in rr)
        strata.append({'task':task,'method':method,'budget':budget,'truncation_status':name,
                       'runs':n,'unique_questions':len({r['id'] for r in rr}),
                       'correct':correct,'missing_answers':missing,'incorrect_answers':wrong,
                       'accuracy':rate(correct,n),'missing_answer_rate':rate(missing,n)})
    return ([role_metrics(task,method,role,cc,budget) for role,cc in sorted(roles.items())],
            strata,run_details)


def included_hashes(cov):
    return {j['path']:j['sha256'] for b in cov['batches'] if b['included'] for j in b['jobs']}


def verify_snapshot(expected, actual):
    for key in ('complete_batches','included_observations','dataset_sha256','plan_sha256'):
        primary.require(expected[key] == actual[key], f'Primary snapshot mismatch: {key}')
    primary.require(included_hashes(expected)==included_hashes(actual), 'Primary checkpoint hashes differ')


def fmt(v):
    return 'NA' if v is None else f'{v:.1%}'


def report(out, cov, roles, strata):
    lines = ['# Budget fragmentation and failure analysis', '',
             f"Complete batches: {cov['complete_batches']}; observations: {cov['included_observations']}.",
             '', 'The analysis is descriptive. Truncation is an observed generation finish reason, not an account quota error. '
             'The relation between truncation and accuracy is observational and does not establish causality. '
             'Repeated executions of a question are not independent benchmark items.', '',
             '## Accuracy and answer failures by truncation status', '',
             '| Task | Method | Status | Runs | Accuracy | Missing answers | Incorrect extracted answers |',
             '|---|---|---|---:|---:|---:|---:|']
    for r in strata:
        lines.append(f"| {r['task']} | {r['method']} | {r['truncation_status']} | {r['runs']} | {fmt(r['accuracy'])} | {r['missing_answers']} | {r['incorrect_answers']} |")
    lines += ['', '## Roles with the highest observed truncation rates', '',
              '| Task | Method | Role | Known finishes | Truncated | Rate |', '|---|---|---|---:|---:|---:|']
    for r in sorted((r for r in roles if r['truncation_rate_known'] is not None),
                    key=lambda r:(-r['truncation_rate_known'],-r['known_finish_reasons'],r['task'],r['method'],r['role']))[:15]:
        lines.append(f"| {r['task']} | {r['method']} | {r['role']} | {r['known_finish_reasons']} | {r['truncated_calls']} | {fmt(r['truncation_rate_known'])} |")
    lines += ['', 'Unknown finish reasons are counted separately and excluded from role-level rate denominators. '
              'An execution with at least one known truncation is classified as truncated; otherwise an unknown finish reason makes its status unknown. '
              'Utilization is the mean of per-call completion tokens divided by that call\'s allocated limit, only where both are recorded. '
              'Values above 100% are reported, not clipped. The sum of issued call budgets can be lower than the overall allowance if calls are skipped. '
              'Differences may reflect question difficulty, method design, context length and budget allocation; no causal or equal-FLOP claim is made.',
              '', 'See role_summary.csv, failure_strata.csv, and execution_failures.csv for all counts.']
    (out/'FAILURE_FINDINGS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def analyze(source, out, max_batches=6, coverage=None):
    source=source.resolve(); out=out.resolve()
    primary.require(not out.is_relative_to(source),'Output must be outside source')
    primary.require(not out.exists(),'Use a new output directory')
    expected=primary.read_json(coverage) if coverage else None
    if expected is not None:
        max_batches=expected['complete_batches']
    plan,groups,cov=primary.load_campaign(source,max_batches)
    if expected is not None:
        verify_snapshot(expected,cov)
    role_rows=[]; strata=[]; detail=[]
    for (task,method),files in groups.items():
        rr,ss,dd=run_metrics(task,method,[r for d in files for r in d['runs']],plan['tasks'][task]['budgets'][method])
        role_rows.extend(rr); strata.extend(ss); detail.extend(dd)
    out.mkdir(parents=True)
    (out/'evaluation_coverage.json').write_text(json.dumps(cov,indent=2)+'\n',encoding='utf-8')
    if not cov['complete_batches']:
        print('No complete balanced batch yet. Coverage only.'); return cov
    primary.csv_write(out/'role_summary.csv',role_rows)
    primary.csv_write(out/'failure_strata.csv',strata)
    primary.csv_write(out/'execution_failures.csv',detail)
    report(out,cov,role_rows,strata)
    print(f"Failure analysis: {cov['included_observations']} executions, {len(role_rows)} role summaries, {len(strata)} strata; saved to {out}")
    return cov


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--max-batches',type=int,choices=range(1,7),default=6)
    p.add_argument('--coverage',type=Path,help='Pin to evaluation_coverage.json from a primary analysis')
    args=p.parse_args(); analyze(args.source,args.out,args.max_batches,args.coverage)


if __name__=='__main__': main()
