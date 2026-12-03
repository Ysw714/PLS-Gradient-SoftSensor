# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Separate original3, added2 and all5 seeds; preserve negative findings."""
from pathlib import Path
import json,numpy as np,csv
O=Path(__file__).resolve().parent;W=O.parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
s=read(O/'source_frozen.json');known=np.isin(np.arange(21),[0,1,10]);draws=np.random.default_rng(2026092803).integers(0,10,(2000,10));allresults={};csvrows=[]
for batch in ['main','later']:
    root=W/('final_erm_221_230_v1' if batch=='main' else 'mamba_direction_transfer_20260918/completion_package/heldout231_240')
    policies={}
    with np.load(root/'trajectory_mse.npz') as z:
        if batch=='main':
            for method,key in [('erm','baseline'),('pls','pls10'),('pca','pca10'),('global','global1')]:policies[method]=z[key]
        else:
            for method in ['erm','pls']:policies[method]=np.stack([z[f'tcn_{method}_s{seed}'] for seed in [45,46,47]])
    if batch=='later':
        with np.load(O/'old_later_controls.npz') as z:
            for method in ['pca','global']:policies[method]=np.stack([z[f'{method}_{seed}'] for seed in [45,46,47]])
    with np.load(W/f'review_validation_20260928/{batch}/external_trajectory_mse.npz') as z:policies['gdro']=np.stack([z[f'gdro_{seed}'] for seed in [45,46,47]]);linear=z['linear_pls']
    oldsel=read(W/'direction_pairing_validation_20260922/source_frozen.json')
    with np.load(W/f'direction_pairing_validation_20260922/{batch}/trajectory_mse.npz') as z:
        for i,q in enumerate([2026092201,2026092202,2026092203],1):
            choices=sorted([r for r in oldsel['choices'] if r['qid']==q],key=lambda r:r['seed'])
            policies[f'q{i}']=np.stack([z[c['budget_key']] for c in choices])
    with np.load(O/batch/'trajectory_mse.npz') as z:
        for name,keys in s['policies'].items():policies[name]=np.concatenate([policies[name],np.stack([z[keys[str(seed)]] for seed in [48,49]])])
    assert all(c.shape==(5,21,10) for c in policies.values())
    np.savez_compressed(O/batch/'combined5_cubes.npz',**policies)
    groups={}
    for label,ids in [('original3',[0,1,2]),('added2',[3,4]),('all5',[0,1,2,3,4])]:
        metrics={};boot={}
        for name,c in policies.items():
            c=c[ids];metrics[name]={};boot[name]={}
            for group,mask in [('known',known),('unseen',~known)]:
                values=np.sqrt(c[:,mask,:].mean((1,2)))
                metrics[name][group]={'mean':float(values.mean()),'sd':float(values.std(ddof=1)),'per_seed':values.tolist()}
                boot[name][group]=np.sqrt(c[:,mask,:].mean(1)[:,draws].mean(2)).mean(0)
            csvrows.append({'batch':batch,'seed_group':label,'method':name,'known_mean':metrics[name]['known']['mean'],'known_sd':metrics[name]['known']['sd'],'unseen_mean':metrics[name]['unseen']['mean'],'unseen_sd':metrics[name]['unseen']['sd']})
        contrasts={}
        for ctrl in policies:
            if ctrl=='pls':continue
            a,b=metrics['pls'],metrics[ctrl];gains=100*(1-np.array(a['unseen']['per_seed'])/np.array(b['unseen']['per_seed']))
            contrasts[ctrl]={'unseen_gain_pct':100*(1-a['unseen']['mean']/b['unseen']['mean']),'known_cost_pct':100*(a['known']['mean']/b['known']['mean']-1),'per_seed_unseen_gain_pct':gains.tolist(),'positive_seed_count':int(np.sum(gains>0)),'unseen_gain_ci95':np.quantile(100*(1-boot['pls']['unseen']/boot[ctrl]['unseen']),[.025,.975]).tolist(),'known_cost_ci95':np.quantile(100*(boot['pls']['known']/boot[ctrl]['known']-1),[.025,.975]).tolist()}
        null_mean=np.array([metrics[q]['unseen']['per_seed'] for q in ['q1','q2','q3']]).mean(0)
        ng=100*(1-np.array(metrics['pls']['unseen']['per_seed'])/null_mean)
        groups[label]={'seeds':[45+i for i in ids],'metrics':metrics,'PLS_vs':contrasts,'PLS_gain_vs_Q_average_per_seed':ng.tolist()}
    faultresults={}
    for ctrl in ['erm','pca','global','gdro']:
        a=np.sqrt(policies['pls'].mean(2)).mean(0);b=np.sqrt(policies[ctrl].mean(2)).mean(0);gain=100*(1-a/b)
        faultresults[ctrl]={'all21_gain_pct':gain.tolist(),'unseen_positive_count':int(np.sum(gain[~known]>0))}
    allresults[batch]={'groups':groups,'faults':faultresults,'linear_PLS_single_fit':{'known':float(np.sqrt(linear[known].mean())),'unseen':float(np.sqrt(linear[~known].mean()))}}
out={'complete':True,'new_fits':40,'batches':allresults,'uncertainty':'Run conditional intervals, not training-population CI','old3_reported_separately':True,'no_target_tuning':True}
(O/'summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
with (O/'五种子总体结果.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(csvrows[0]));w.writeheader();w.writerows(csvrows)
for batch,r in allresults.items():
    print(batch)
    for group in ['added2','all5']:print(group,{k:round(v['unseen_gain_pct'],4) for k,v in r['groups'][group]['PLS_vs'].items()})
