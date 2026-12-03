# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
OUT=Path(__file__).resolve().parent;PREV=OUT.parent/'experiment_directional_strength_v1'
s=json.loads((OUT/'source_selection.json').read_text(encoding='utf-8'));p=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
checks=0
def check(v):
    global checks
    assert bool(v);checks+=1
for f,h in p['hashes'].items():
    obj=hashlib.sha256()
    with open(f,'rb') as stream:
        for chunk in iter(lambda:stream.read(4194304),b''):obj.update(chunk)
    check(obj.hexdigest()==h)
with np.load(OUT/'source_diagnostics.npz') as a:
    check(np.array_equal(np.unique(a['run']),np.arange(26,33)))
    for r in s['details']:
        check(abs(a[r['key']+'_loss'].mean()-r['mse'])<1e-12)
        for i,run in enumerate(range(26,33)):
            mask=a['run']==run
            check(abs(a[r['key']+'_loss'][mask].mean()-r['run_mse'][i])<1e-12)
            for j,kind in enumerate(['global','random','quality']):check(abs(a[r['key']+'_energy'][mask,j].mean()-r['run_sensitivity'][kind][i])<1e-12)
for choice in s['selections']+s['stability']:
    ids=[i for i in range(7) if i+26!=choice['omitted_run']]
    baseline=next(r for r in s['details'] if r['seed']==choice['seed'] and r['kind']=='baseline')
    losses=np.array(baseline['run_mse'])[ids]
    bound=losses.mean()+choice['multiplier']*losses.std(ddof=1)/np.sqrt(len(ids))
    check(abs(bound-choice['bound'])<1e-14)
    cand=[r for r in s['details'] if r['seed']==choice['seed'] and r['kind'] in ['baseline',choice['method']]]
    eligible=[r for r in cand if np.mean(np.array(r['run_mse'])[ids])<=bound+1e-15]
    winner=min(eligible,key=lambda r:(np.mean(np.array(r['run_sensitivity'][choice['method']])[ids]),np.mean(np.array(r['run_mse'])[ids]),r['strength']))
    check(winner['key']==choice['key'])
    check(set(choice['eligible'])=={r['key'] for r in eligible})
df=pd.read_csv(OUT/'tolerance_results.csv')
with np.load(PREV/'predictions.npz') as pred:
    for row in df.itertuples():
        mask=np.isin(pred['fault'],[0,1,10]);mask=mask if row.subset=='known' else ~mask
        err=pred[row.key][mask].astype(float)-pred['y'][mask].astype(float)
        check(abs(np.sqrt(np.mean(err**2))-row.rmse)<1e-12)
check(len(s['details'])==20 and len(s['selections'])==24 and len(s['stability'])==42)
(OUT/'verification.json').write_text(json.dumps(dict(passed=True,checks=checks,new_training=0,scope='Original hashes, per-Run error/gradient replay, all thresholds and selections independently recomputed, all selected aggregate target RMSE recomputed from existing predictions.'),indent=2),encoding='utf-8')
print('VERIFIED',checks)
