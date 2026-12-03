# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Evaluate only configurations selected on source validation, after all training."""
import sys,json
from pathlib import Path
sys.dont_write_bytecode=True
OUT=Path(__file__).resolve().parent;P=OUT.parent/'experiment_unseen33_v1'
sys.path.insert(0,str(P))
import common as base
from common import np,torch,TCN_Baseline,DATA,sha
def save(n,o):(OUT/n).write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
if (OUT/'evaluation.json').exists():raise SystemExit('Evaluation complete; do not repeat.')
trained=json.loads((OUT/'training_complete.json').read_text(encoding='utf-8'))
norm=np.load(OUT/'normal_minmax.npz');lo=norm['x_low'];span=norm['x_range'];yl=float(norm['y_low']);ys=float(norm['y_range'])
with np.load(DATA) as d:
    known_x=torch.tensor((d['X_test'].astype('float32')-lo)/span)
    known=dict(y=d['Y_test'].astype('float32').ravel(),fault=np.array([0,1,10])[d['M_test'].astype(int)],run=np.tile(np.repeat(np.arange(33,41),469),3))
with np.load(P/'testing_rows.npz') as d:
    test_x=np.concatenate([np.lib.stride_tricks.sliding_window_view((a-lo)/span,32,axis=0).transpose(0,2,1) for a in d['x']])
    test_x=torch.tensor(test_x.copy())
    test=dict(y=d['y'][:,31:].ravel(),fault=d['fault'][:,31:].ravel(),run=d['run'][:,31:].ravel())
    assert not d['duplicate_training_window'].any()
physical_scale=float(np.load(P/'scalers.npz')['y_scale'][0]);cache={};replays=[]
for selected in trained['selected']:
    key=selected['rule']+'_'+selected['method'];digest=selected['checkpoint_sha256']
    path=OUT/selected['name']/(selected['rule']+'.pt');assert sha(path)==digest
    if digest not in cache:
        m=TCN_Baseline(input_dim=33,hidden_dim=64);m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        with np.load(DATA) as d:
            v=torch.tensor((d['X_val'].astype('float32')-lo)/span);vy=(d['Y_val'].astype('float32').ravel()-yl)/ys;vg=d['M_val'].astype(int)
        pv=base.infer(m,v);vgm=[base.mse(pv[vg==g],vy[vg==g]) for g in range(3)]
        replay=float(np.mean(vgm)) if selected['rule']=='mean' else max(vgm)
        assert abs(replay-selected['score'])<1e-10;replays.append(dict(key=key,score=replay))
        cache[digest]=(base.infer(m,known_x)*ys+yl,base.infer(m,test_x)*ys+yl)
    known[key],test[key]=cache[digest]
    print('EVALUATED',key,selected['name'],flush=True)
np.savez_compressed(OUT/'known_predictions.npz',**known);np.savez_compressed(OUT/'testing_predictions.npz',**test)
def met(y,p):
    y=y.astype(float);e=p.astype(float)-y;var=np.mean((y-y.mean())**2)
    return dict(n=len(y),rmse=float(np.mean(e**2)**.5),rmse_physical=float(np.mean(e**2)**.5*physical_scale),
        mae=float(np.abs(e).mean()),bias=float(e.mean()),r2=float(1-np.mean(e**2)/var) if var>0 else None)
rows=[]
for panel,pack in [('known',known),('testing',test)]:
    for selected in trained['selected']:
        key=selected['rule']+'_'+selected['method'];masks={'all':np.ones(len(pack['y']),bool)}
        if panel=='testing':masks.update(known=np.isin(pack['fault'],[0,1,10]),unseen=~np.isin(pack['fault'],[0,1,10]))
        for subset,mask in masks.items():rows.append(dict(panel=panel,key=key,level='aggregate',subset=subset,fault=-1,run=-1,**met(pack['y'][mask],pack[key][mask])))
        for f in np.unique(pack['fault']):
            mask=pack['fault']==f
            rows.append(dict(panel=panel,key=key,level='fault',subset='known' if f in [0,1,10] else 'unseen',fault=int(f),run=-1,**met(pack['y'][mask],pack[key][mask])))
            for run in np.unique(pack['run']):
                take=mask&(pack['run']==run)
                if take.any():rows.append(dict(panel=panel,key=key,level='run',subset='known' if f in [0,1,10] else 'unseen',fault=int(f),run=int(run),**met(pack['y'][take],pack[key][take])))
macro=[]
for selected in trained['selected']:
    key=selected['rule']+'_'+selected['method']
    for subset in ['known','unseen']:
        group=[row for row in rows if row['panel']=='testing' and row['key']==key and row['level']=='fault' and row['subset']==subset]
        macro.append(dict(key=key,subset=subset,macro_fault_rmse=float(np.mean([v['rmse'] for v in group])),worst_fault_rmse=max(v['rmse'] for v in group)))
import pandas as pd
pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
table=pd.DataFrame(rows);table[(table.panel=='testing')&(table.level=='fault')].pivot(index='fault',columns='key',values='rmse').to_csv(OUT/'all_fault_rmse.csv',encoding='utf-8-sig')
save('evaluation.json',dict(selected=trained['selected'],selection_replays=replays,aggregate=[v for v in rows if v['level']=='aggregate'],macro=macro,
    test_used_for_selection=False,all21_backgrounds=True,unique_checkpoints_inferred=len(cache)))
print('EVALUATION COMPLETE',flush=True)
