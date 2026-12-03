# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
import sys,json
from pathlib import Path
sys.dont_write_bytecode=True
OUT=Path(__file__).resolve().parent;P=OUT.parent/'experiment_unseen33_v1';sys.path.insert(0,str(P))
from common import np,torch,DATA,sha
import pandas as pd
protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
trained=json.loads((OUT/'training_complete.json').read_text(encoding='utf-8'))
ev=json.loads((OUT/'evaluation.json').read_text(encoding='utf-8'));checks=0
assert len(trained['records'])==10
assert len(set(v['initial_hash'] for v in trained['records']))==1
for rec in trained['records']:
    history=json.loads((OUT/rec['name']/'history.json').read_text());last=np.ones(3)/3
    for row in history:
        alpha=np.array(row['alpha']);assert abs(alpha.sum()-1)<1e-6 and (alpha>0).all()
        assert np.all(np.array(row['sample_ess_fraction'])<=1.000001)
        if rec['method']=='ERM':np.testing.assert_allclose(alpha,[1/3]*3,rtol=1e-6)
        else:
            logits=np.log(last)+rec['eta']*280*np.array(row['weighted_risk']);expected=np.exp(logits-logits.max());expected/=expected.sum()
            np.testing.assert_allclose(alpha,expected,rtol=1e-4,atol=1e-5)
        last=alpha;checks+=1
    for rule,key in [('mean','val_mse'),('worst','val_worst')]:
        assert rec[rule+'_epoch']==int(np.argmin([h[key] for h in history]))+1
        assert sha(OUT/rec['name']/(rule+'.pt'))==rec['hashes'][rule]
for selected in trained['selected']:
    candidates=[v for v in trained['records'] if v['method']==selected['method']]
    best=min(candidates,key=lambda r:r[selected['rule']+'_score'])
    assert best['name']==selected['name']
frame=pd.read_csv(OUT/'metrics.csv');scale=float(np.load(P/'scalers.npz')['y_scale'][0])
for panel in ['known','testing']:
    with np.load(OUT/f'{panel}_predictions.npz') as d:
        if panel=='testing':assert len(d['y'])==58527 and set(d['fault'])==set(range(21))
        for row in frame[frame.panel==panel].itertuples():
            mask=np.ones(len(d['y']),bool)
            if row.level=='aggregate' and row.subset!='all':mask&=np.isin(d['fault'],[0,1,10])==(row.subset=='known')
            if row.fault!=-1:mask&=d['fault']==row.fault
            if row.run!=-1:mask&=d['run']==row.run
            y=d['y'][mask].astype(float);z=d[row.key][mask].astype(float);e=z-y
            assert len(y)==row.n and np.isfinite(z).all()
            values=[np.sqrt(np.mean(e**2)),np.sqrt(np.mean(e**2))*scale,np.mean(abs(e)),np.mean(e),1-np.sum(e**2)/np.sum((y-y.mean())**2)]
            np.testing.assert_allclose(values,[row.rmse,row.rmse_physical,row.mae,row.bias,row.r2],rtol=1e-10,atol=1e-10);checks+=5
for item in ev['macro']:
    g=frame[(frame.panel=='testing')&(frame.level=='fault')&(frame.key==item['key'])&(frame.subset==item['subset'])]
    np.testing.assert_allclose([g.rmse.mean(),g.rmse.max()],[item['macro_fault_rmse'],item['worst_fault_rmse']],rtol=1e-12);checks+=2
assert all(sha(Path(f))==h for f,h in protocol['hashes'].items())
with np.load(DATA) as d,np.load(OUT/'normal_minmax.npz') as s:
    normal=d['X_train'][d['M_train']==0].astype('float32');y=d['Y_train'][d['M_train']==0].astype('float32')
    np.testing.assert_array_equal(s['x_low'],normal.min((0,1)));np.testing.assert_array_equal(s['x_range'],normal.max((0,1))-normal.min((0,1)))
    assert s['y_low']==y.min() and s['y_range']==np.ptp(y)
out=dict(passed=True,checks=checks,all10_configurations_complete=True,all_initial_states_identical=True,
    validation_only_selection_verified=True,group_weight_updates_verified=True,normalization_training_only=True,
    all21_backgrounds_preserved=True,old_source_files_unchanged=True,
    limitation='Normalized-risk algorithm migration, not exact author code replication; checks do not establish universal literature gap.')
(OUT/'verification.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out))
