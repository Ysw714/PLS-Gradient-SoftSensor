# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
from common_strength import *
import pandas as pd,hashlib
t=json.loads((OUT/'training_complete.json').read_text(encoding='utf-8'))
p=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
e=json.loads((OUT/'evaluation.json').read_text(encoding='utf-8'))
checks=0
def check(v):
    global checks
    assert bool(v);checks+=1
check(len(t['records'])==20 and t['new_fits']==12)
for f,h in p['hashes'].items():check(sha(Path(f))==h)
norm=np.load(ROB/'normal_minmax.npz');ys=float(norm['y_range']);yl=float(norm['y_low'])
with np.load(DATA) as d:
    vx=torch.tensor((d['X_val'].astype('float32')-norm['x_low'])/norm['x_range'])
    vy=(d['Y_val'].astype('float32').ravel()-yl)/ys
    vg=d['M_val'].astype(int)
with np.load(OUT/'predictions.npz') as pred,np.load(OUT/'source_predictions.npz') as source:
    check(len(pred['y'])==195090)
    check(np.array_equal(np.unique(pred['run']),np.arange(101,111)))
    check(np.array_equal(np.unique(pred['fault']),np.arange(21)))
    for r in t['records']:
        torch.manual_seed(r['seed']);m=TCN_Baseline(input_dim=33,hidden_dim=64)
        digest=hashlib.sha256(b''.join(v.numpy().tobytes() for v in m.state_dict().values())).hexdigest()
        check(digest==r['initial_hash'])
        history=json.loads((Path(r['folder'])/'history.json').read_text(encoding='utf-8'))
        for rule in ['mean','worst']:
            k=f"s{r['seed']}_{r['kind']}_l{r['strength']:g}_{rule}"
            f=Path(r['folder'])/(rule+'.pt');check(sha(f)==r['hashes'][rule])
            score_key='val_mse' if rule=='mean' else 'val_worst'
            check(abs(min(h[score_key] for h in history)-r[rule+'_score'])<1e-12)
            check(next(h for h in history if h['epoch']==r[rule+'_epoch'])[score_key]==r[rule+'_score'])
            m.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
            vp=base.infer(m,vx);check(np.allclose(vp,source[k],atol=1e-8,rtol=0))
            gm=[base.mse(vp[vg==g],vy[vg==g]) for g in range(3)]
            check(abs((np.mean(gm) if rule=='mean' else max(gm))-r[rule+'_score'])<1e-10)
            for subset in ['known','unseen']:
                mask=np.isin(pred['fault'],[0,1,10]);mask=mask if subset=='known' else ~mask
                rmse=base.mse(pred[k][mask],pred['y'][mask])**.5
                row=next(a for a in e['aggregate'] if a['key']==k and a['subset']==subset)
                check(abs(rmse-row['rmse'])<1e-12)
    # One actual new target trajectory replay for every checkpoint, beyond metric arithmetic.
    with np.load(PREV/'confirmation_rows.npz') as raw:
        a=raw['x'][0];fault=int(raw['fault'][0,31]);run=int(raw['run'][0,31])
    w=np.lib.stride_tricks.sliding_window_view((a-norm['x_low'])/norm['x_range'],32,axis=0).transpose(0,2,1).copy()
    mask=(pred['fault']==fault)&(pred['run']==run)
    for r in t['records']:
        for rule in ['mean','worst']:
            m=TCN_Baseline(input_dim=33,hidden_dim=64)
            m.load_state_dict(torch.load(Path(r['folder'])/(rule+'.pt'),map_location='cpu',weights_only=True))
            z=base.infer(m,torch.tensor(w))*ys+yl
            k=f"s{r['seed']}_{r['kind']}_l{r['strength']:g}_{rule}"
            check(np.allclose(z,pred[k][mask],atol=1e-7,rtol=0))
for selected in t['selected']:
    cand=[r for r in t['records'] if r['seed']==selected['seed'] and r['kind'] in ['baseline',selected['method']]]
    winner=min(cand,key=lambda r:(r[selected['rule']+'_score'],r['strength']))
    check(winner['folder']==selected['folder'])
for d in e['diagnostics']:
    check(abs(d['gradient_total']-d['gradient_parallel']-d['gradient_complement'])<1e-4*max(d['gradient_total'],1e-8))
    check(all(np.isfinite(v['rms_derivative']) for v in d['finite_difference']))
save('verification.json',dict(passed=True,checks=checks,scope='Original hashes, model initialization, checkpoint selection, all source checkpoint replay, all aggregate metric replay, 1 target trajectory/checkpoint replay, strength selection and gradient decomposition.'))
print('VERIFIED',checks)
