# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
import json
from pathlib import Path
import numpy as np,pandas as pd
OUT=Path(__file__).resolve().parent;PREV=OUT.parent/'experiment_directional_strength_v1'
assert not (OUT/'evaluation.json').exists()
s=json.loads((OUT/'source_selection.json').read_text(encoding='utf-8'))
metrics=pd.read_csv(PREV/'metrics.csv')
prior=json.loads((PREV/'evaluation.json').read_text(encoding='utf-8'))
rows=[]
for choice in s['selections']:
    for subset in ['known','unseen']:
        a=metrics[(metrics.key==choice['key'])&(metrics.level=='aggregate')&(metrics.subset==subset)].iloc[0]
        faults=metrics[(metrics.key==choice['key'])&(metrics.level=='fault')&(metrics.subset==subset)]
        rows.append(dict(**{k:v for k,v in choice.items() if k!='eligible'},subset=subset,rmse=float(a.rmse),macro_rmse=float(faults.rmse.mean()),worst_fault_rmse=float(faults.rmse.max())))
df=pd.DataFrame(rows);df.to_csv(OUT/'tolerance_results.csv',index=False,encoding='utf-8-sig')
stability=[]
for seed in [43,44]:
    for method in ['global','random','quality']:
        choices=[r for r in s['stability'] if r['seed']==seed and r['method']==method]
        full=next(r for r in s['selections'] if r['seed']==seed and r['method']==method and r['multiplier']==1)
        counts={str(l):sum(r['strength']==l for r in choices) for l in [0,.1,1,10]}
        stability.append(dict(seed=seed,method=method,full_strength=full['strength'],leave_one_run_counts=counts,agreement=sum(r['key']==full['key'] for r in choices),total=7))
comparisons=[]
main=df[(df.multiplier==1)&(df.subset=='unseen')]
for control in ['baseline','global','random']:
    qa=main[main.method=='quality'].sort_values('seed').rmse.to_numpy()
    if control=='baseline':ba=metrics[(metrics.kind=='baseline')&(metrics.rule=='mean')&(metrics.level=='aggregate')&(metrics.subset=='unseen')].sort_values('seed').rmse.to_numpy()
    else:ba=main[main.method==control].sort_values('seed').rmse.to_numpy()
    comparisons.append(dict(control=control,quality_mean=float(qa.mean()),control_mean=float(ba.mean()),gain_pct=float(100*(1-qa.mean()/ba.mean())),seed_gains_pct=(100*(1-qa/ba)).tolist()))
old=[r for r in prior['pipeline'] if r['rule']=='mean' and r['subset']=='unseen']
summary=dict(primary=main.to_dict('records'),stability=stability,comparisons=comparisons,previous_source_minimum=old,
    caveat='New heuristic developed after earlier target review; selection code uses only source arrays, but evidence is retrospective. Only2 seeds/7 source Runs. SEM baseline variability is NOT paired excess-risk uncertainty or equivalence margin. Leave-one check reuses already-selected checkpoints, not cross-validation.')
(OUT/'evaluation.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
print(main[['seed','method','strength','rmse','worst_fault_rmse']].to_string(index=False))
print(df.query("subset=='unseen'").groupby(['multiplier','method']).agg(strengths=('strength',list),mean_rmse=('rmse','mean')).to_string())
print(json.dumps(stability,indent=2));print(json.dumps(comparisons,indent=2))
