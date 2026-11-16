"""Publish aggregate diagnostics from completed run artifacts; no model/data text."""
import collections as C
import hashlib
import json
import math
from pathlib import Path
import statistics as S
import zipfile

ROOT=Path(__file__).resolve().parents[1]
archives=[zipfile.ZipFile(p) for p in sorted(ROOT.glob('qwen2_author*.zip'))]
files={n:z for z in archives for n in z.namelist()}
provenance={}


def read(suffix,lines=False):
    names=[n for n in files if n.endswith(suffix)]
    assert len(names)==1,(suffix,names)
    n=names[0];raw=files[n].read(n)
    provenance[suffix]={'member':n,'sha256':hashlib.sha256(raw).hexdigest()}
    return [json.loads(x) for x in raw.splitlines() if x.strip()] if lines else json.loads(raw)


def mean(values):
    values=[v for v in values if v is not None]
    return S.mean(values) if values else None


def grouped(rows,key):
    groups=C.defaultdict(list)
    for r in rows:groups[r[key]].append(r)
    return groups


r=read('/result.json');best=r['best_step'];last=r['step']
h=read('/history.jsonl',True)
assert len(h)==last and [x['global_step'] for x in h]==list(range(1,last+1))
meta=read('/tracking/metadata.json')
out={'experiment':'qwen2_author_base_seed42_v3','best_step':best,'last_step':last,
     'scope':'one run, aggregate observations, not causal estimates; no new inference/training',
     'measurement_config':meta['config'],
     'coverage':{'selected_routers':len(meta['selected_routers']),'selected_adapters':len(meta['selected_adapters']),
                 'gradient_tensor_count':len(meta['gradient_tensors']),'probe_rows':meta['probe_rows']},
     'aggregation':'Unweighted means of observed router/module records unless stated otherwise; variable training batches, not a fixed-input causal layer comparison.'}
out['runtime']={'training_seconds':r['training_seconds'],'train_seconds_per_step':r['training_seconds']/last,
 'validation_seconds':sum(x.get('time/validation_seconds',0) for x in h),
 'tracking_after_update_seconds':sum(x.get('time/tracking_after_update_seconds',0) for x in h),
 'tracking_observation_seconds':sum(x.get('time/tracking_observation_seconds',0) for x in h),
 'peak_allocated_gib':max(x['memory/peak_allocated_gib'] for x in h),
 'peak_reserved_gib_observed':max(x.get('memory/reserved_gib_now',0) for x in h),
 'scope':'training_seconds includes in-step instrumentation; observation times overlap training, do not add twice. Excludes setup/baseline/test/checkpoint IO.'}
probe=read('/tracking/probe_history.jsonl',True)
out['fixed_train_probe_nll']=[{k:x[k] for k in ['step','train_probe_nll','rows','max_source_length','max_target_length']} for x in probe]
out['validation_trajectory']=[{'step':x['global_step'],'mean':x['validation/average_accuracy'],'openbookqa':x['validation/openbookqa']} for x in h if 'validation/average_accuracy' in x]
out['loss_snapshots']=[{k:v for k,v in x.items() if k in ['global_step','train/lm_loss','train/token_aux','train/task_aux','train/total_loss','train/backward_objective_sum']} for x in h if x['global_step'] in [1,best,last]]
route=read('/tracking/routing.jsonl',True)
out['routing_snapshots']=[]
for step in [1,best,last]:
    for kind,rs in grouped([x for x in route if x['step']==step],'kind').items():
        keys=['mean_entropy','marginal_entropy','effective_experts','unselected_expert_fraction','second_mean','margin_mean']
        out['routing_snapshots'].append({'step':step,'kind':kind,'observed_routers':len(rs),**{k:mean(x[k] for x in rs) for k in keys}})
out['layer_gate_at_best']=[{k:x[k] for k in ['step','router','n','mean_entropy','marginal_entropy','effective_experts','selection_fraction','mean_probability','unselected_expert_fraction']} for x in route if x['step']==best and x['kind']=='gate_all']
grads=read('/tracking/gradient_conflict.jsonl',True)
out['gradient_snapshots']=[x for x in grads if x['step'] in [1,best,last]]
out['gradient_by_group']=[]
for group,rs in grouped(grads,'group').items():
    valid=[x['cosine'] for x in rs if x['cosine'] is not None]
    ratios=[x['aux_lm_ratio'] for x in rs if x['aux_lm_ratio'] is not None]
    out['gradient_by_group'].append({'group':group,'observations':len(rs),'valid_cosines':len(valid),
        'negative_cosines':sum(v<0 for v in valid),'mean_cosine':mean(valid),
        'median_weighted_aux_lm_ratio':S.median(ratios) if ratios else None,
        'tensor_names':rs[0]['tensors'],'scope':rs[0]['scope']})
experts=read('/tracking/experts.jsonl',True)
out['expert_snapshots']=[]
for step in sorted({x['step'] for x in experts}):
    for module,rs in grouped([x for x in experts if x['step']==step],'module').items():
        def offdiag(x,key):
            m=x[key];return mean(m[i][j] for i in range(len(m)) for j in range(len(m)) if i!=j)
        out['expert_snapshots'].append({'step':step,'module':module,'observations':len(rs),
           'tokens_per_observation':[x['tokens'] for x in rs],
           'mean_offdiag_cosine':mean(offdiag(x,'cosine') for x in rs),
           'mean_offdiag_linear_cka':mean(offdiag(x,'linear_cka') for x in rs),
           'mean_cancellation_ratio':mean(x.get('cancellation_ratio') for x in rs),
           'max_zero_output_experts':max(x['zero_output_experts'] for x in rs)})
ranks=read('/tracking/ranks.jsonl',True)
out['rank_observed_steps']=sorted({x['step'] for x in ranks})
out['rank_snapshots']=[]
for step in out['rank_observed_steps']:
    for module,rs in grouped([x for x in ranks if x['step']==step],'module').items():
        out['rank_snapshots'].append({'step':step,'module':module,'experts':len(rs),
          'mean_effective_rank':mean(x['effective_rank'] for x in rs),
          'min_effective_rank':min(x['effective_rank'] for x in rs),
          'mean_unscaled_BA_norm':mean(x['delta_weight_norm'] for x in rs)})
tasks=read('/tracking/task_probe.jsonl',True)
out['task_probe_snapshots']=[]
for step in sorted({x['step'] for x in tasks}):
    rs=[x for x in tasks if x['step']==step]
    out['task_probe_snapshots'].append({'step':step,'routers':len(rs),
       'mean_distinct_pairs':mean(x['distinct_pairs'] for x in rs),'mean_effective_pairs':mean(x['effective_pairs'] for x in rs),
       'mean_mixture_ami':mean(x['mixture_information'].get('adjusted_mi') for x in rs),
       'task_information_support':[dict(router=x['router'],**x['task_information']) for x in rs],
       'scope':'fixed TRAIN probe, not unseen MMLU task generalization'})
variants=read('/tracking/task_variants.jsonl',True)
out['input_sensitivity_snapshots']=[]
for step in sorted({x['step'] for x in variants}):
    for variant,rs in grouped([x for x in variants if x['step']==step],'variant').items():
        out['input_sensitivity_snapshots'].append({'step':step,'variant':variant,'routers':len(rs),
           'mean_js_nats':mean(x['js_nats'] for x in rs),'mean_pair_change_fraction':mean(x['pair_change_fraction'] for x in rs),
           'scope':'task encoder only; drop_first_line may change meaning; not accuracy robustness'})
out['ablations']=read('/tracking/ablations.jsonl',True)
out['ablation_coverage']={'observed_modes':sorted({x['mode'] for x in out['ablations']}),
    'observed_routers':sorted({x['router'] for x in out['ablations']}),
    'observed_steps':sorted({x['step'] for x in out['ablations']}),
    'scope':'8-row train probe, one router per intervention. token_only/task_only were configured but not observed; selected first two layer12 routers are token-only. Not a hybrid-router causal ablation.'}
updates=read('/tracking/updates.jsonl',True)
out['updates']={'observations':len(updates),'at_best':[x for x in updates if x['step']==best],
                'scope':'representative tensors; zero denominators produce null relative_update'}
out['test_calibration']={k:{key:v['calibration'][key] for key in ['n','option_nll','brier','ece','mean_confidence','eligible_n','excluded_n']} for k,v in r['test'].items() if isinstance(v,dict)}
out['provenance']=provenance
path=ROOT/'results/qwen2_author_base_seed42_v3.diagnostics.json'
path.write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
print('Saved',path.name,path.stat().st_size)
print('RUNTIME',out['runtime'])
print('PROBE',out['fixed_train_probe_nll'])
print('ROUTING',[x for x in out['routing_snapshots'] if x['kind'] in ['task_pre','token_pre','gate_all']])
print('GRADIENT_GROUPS',out['gradient_by_group'])
print('TASK_PROBE',[(x['step'],x['mean_mixture_ami'],x['mean_effective_pairs']) for x in out['task_probe_snapshots']])
print('ABLATION_COVERAGE',out['ablation_coverage'])
print('OB_CALIBRATION',out['test_calibration']['openbookqa'])
for z in archives:z.close()
