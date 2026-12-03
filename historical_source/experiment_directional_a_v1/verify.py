# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
from common_a import *
import pandas as pd
t=json.loads((OUT/'training_complete.json').read_text(encoding='utf-8'))
p=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
basis_result=json.loads((OUT/'basis_result.json').read_text(encoding='utf-8'))
assert basis_result['chosen_rank']==min(basis_result['ranks'],key=lambda r:r['source_val_mse'])['rank']
b=np.load(OUT/'basis.npz');q=b['quality'].astype(float);qr=b['random'].astype(float)
assert q.shape==qr.shape==(231,basis_result['chosen_rank'])
for mat in [q,qr]:np.testing.assert_allclose(mat.T@mat,np.eye(mat.shape[1]),atol=1e-6)
expected=np.linalg.qr(b['x_rotations'])[0][:,:q.shape[1]]
np.testing.assert_allclose(q@q.T,expected@expected.T,atol=1e-6)
assert len(t['records'])==6
assert len(set(r['initial_hash'] for r in t['records']))==1
old=t['old_baseline_record'];checks=0
for rec in t['records']:
    history=json.loads((OUT/rec['name']/'history.json').read_text(encoding='utf-8'))
    assert rec['initial_hash']==old['initial_hash']
    for rule,metric in [('mean','val_mse'),('worst','val_worst')]:
        assert rec[rule+'_epoch']==1+int(np.argmin([h[metric] for h in history]))
        assert sha(OUT/rec['name']/(rule+'.pt'))==rec['hashes'][rule]
    for h in history:
        assert h['penalty_mean']>=0
        np.testing.assert_allclose(h['weighted_penalty_mean'],rec['strength']*h['penalty_mean'],rtol=1e-12)
        assert abs(sum(h['alpha'])-1)<1e-6;checks+=2
for sel in t['selected_including_zero']:
    candidates=[r for r in t['records'] if r['kind']==sel['kind']]
    best=min([old]+candidates,key=lambda r:r[sel['rule']+'_score'])
    assert best['name']==sel['name']
frame=pd.read_csv(OUT/'metrics.csv');scale=float(np.load(P/'scalers.npz')['y_scale'][0])
for panel in ['known','testing']:
    with np.load(OUT/f'{panel}_predictions.npz') as d,np.load(ROB/f'{panel}_predictions.npz') as old_predictions:
        if panel=='testing':assert len(d['y'])==58527 and set(d['fault'])==set(range(21))
        for rule in ['mean','worst']:np.testing.assert_array_equal(d[rule+'_baseline'],old_predictions[rule+'_2D_GDRO'])
        for row in frame[frame.panel==panel].itertuples():
            mask=np.ones(len(d['y']),bool)
            if row.level=='aggregate' and row.subset!='all':mask&=np.isin(d['fault'],[0,1,10])==(row.subset=='known')
            if row.fault!=-1:mask&=d['fault']==row.fault
            if row.run!=-1:mask&=d['run']==row.run
            y=d['y'][mask].astype(float);z=d[row.key][mask].astype(float);e=z-y
            assert len(y)==row.n and np.isfinite(z).all()
            values=[np.sqrt(np.mean(e**2)),np.sqrt(np.mean(e**2))*scale,np.mean(abs(e)),np.mean(e),1-np.sum(e**2)/np.sum((y-y.mean())**2)]
            np.testing.assert_allclose(values,[row.rmse,row.rmse_physical,row.mae,row.bias,row.r2],rtol=1e-10,atol=1e-10);checks+=5
assert all(sha(Path(f))==h for f,h in p['hashes'].items())
save('verification.json',dict(passed=True,checks=checks,all6_training_runs_complete=True,baseline_not_retrained=True,
    equal_rank_and_orthonormality=True,PLS_span_correct=True,validation_only_rank_and_strength_selection=True,
    zero_strength_fallback_honored=True,all21_backgrounds_preserved=True,old_sources_unchanged=True))
print('VERIFIED',checks)
