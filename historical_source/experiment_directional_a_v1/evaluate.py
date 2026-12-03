# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
from common_a import *
import pandas as pd
if (OUT/'evaluation.json').exists():raise SystemExit('Evaluation already complete.')
t=json.loads((OUT/'training_complete.json').read_text(encoding='utf-8'))
norm=np.load(ROB/'normal_minmax.npz');lo=norm['x_low'];span=norm['x_range'];yl=float(norm['y_low']);ys=float(norm['y_range'])
with np.load(DATA) as d:
    kx=torch.tensor((d['X_test'].astype('float32')-lo)/span)
    known=dict(y=d['Y_test'].astype('float32').ravel(),fault=np.array([0,1,10])[d['M_test'].astype(int)],run=np.tile(np.repeat(np.arange(33,41),469),3))
with np.load(P/'testing_rows.npz') as d:
    tx=torch.tensor(np.concatenate([np.lib.stride_tricks.sliding_window_view((a-lo)/span,32,axis=0).transpose(0,2,1) for a in d['x']]).copy())
    testing=dict(y=d['y'][:,31:].ravel(),fault=d['fault'][:,31:].ravel(),run=d['run'][:,31:].ravel())
cache={};labels=[];replays=[]
# Reuse old predictions for zero strength, both predeclared selection rules.
for rule in ['mean','worst']:
    key=rule+'_baseline'
    for pack,panel in [(known,'known'),(testing,'testing')]:
        with np.load(ROB/f'{panel}_predictions.npz') as old:
            np.testing.assert_array_equal(pack['y'],old['y']);np.testing.assert_array_equal(pack['fault'],old['fault']);np.testing.assert_array_equal(pack['run'],old['run'])
            pack[key]=old[rule+'_2D_GDRO']
    labels.append(dict(key=key,kind='baseline',rule=rule,status='baseline',strength=0))
for pick in t['nonzero_selected']:
    key=pick['rule']+'_nonzero_'+pick['kind'];path=OUT/pick['name']/(pick['rule']+'.pt')
    assert sha(path)==pick['hash']
    if pick['hash'] not in cache:
        m=TCN_Baseline(input_dim=33,hidden_dim=64);m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        with np.load(DATA) as d:
            v=torch.tensor((d['X_val'].astype('float32')-lo)/span);vy=(d['Y_val'].astype('float32').ravel()-yl)/ys;vg=d['M_val'].astype(int)
        z=base.infer(m,v);g=[base.mse(z[vg==k],vy[vg==k]) for k in range(3)]
        replay=float(np.mean(g)) if pick['rule']=='mean' else max(g)
        assert abs(replay-pick['score'])<1e-10;replays.append(dict(key=key,replay=replay))
        cache[pick['hash']]=(base.infer(m,kx)*ys+yl,base.infer(m,tx)*ys+yl)
    known[key],testing[key]=cache[pick['hash']]
    labels.append(dict(key=key,kind=pick['kind'],rule=pick['rule'],status='nonzero_diagnostic',strength=pick['strength']))
    print('EVALUATED',key,pick['strength'],flush=True)
for pick in t['selected_including_zero']:
    key=pick['rule']+'_selected_'+pick['kind']
    source=pick['rule']+'_baseline' if pick['strength']==0 else pick['rule']+'_nonzero_'+pick['kind']
    known[key]=known[source];testing[key]=testing[source]
    labels.append(dict(key=key,kind=pick['kind'],rule=pick['rule'],status='selected_including_zero',strength=pick['strength']))
scale=float(np.load(P/'scalers.npz')['y_scale'][0])
def met(y,p):
    y=y.astype(float);p=p.astype(float);e=p-y;var=np.mean((y-y.mean())**2)
    return dict(n=len(y),rmse=float(np.mean(e**2)**.5),rmse_physical=float(np.mean(e**2)**.5*scale),mae=float(np.abs(e).mean()),bias=float(e.mean()),r2=float(1-np.mean(e**2)/var))
rows=[]
for panel,pack in [('known',known),('testing',testing)]:
    np.savez_compressed(OUT/f'{panel}_predictions.npz',**pack)
    for label in labels:
        key=label['key'];sets={'all':np.ones(len(pack['y']),bool)}
        if panel=='testing':sets.update(known=np.isin(pack['fault'],[0,1,10]),unseen=~np.isin(pack['fault'],[0,1,10]))
        for subset,mask in sets.items():rows.append(dict(panel=panel,**label,level='aggregate',subset=subset,fault=-1,run=-1,**met(pack['y'][mask],pack[key][mask])))
        for fault in np.unique(pack['fault']):
            mask=pack['fault']==fault
            rows.append(dict(panel=panel,**label,level='fault',subset='known' if fault in [0,1,10] else 'unseen',fault=int(fault),run=-1,**met(pack['y'][mask],pack[key][mask])))
            for run in np.unique(pack['run']):
                take=mask&(pack['run']==run)
                if take.any():rows.append(dict(panel=panel,**label,level='run',subset='known' if fault in [0,1,10] else 'unseen',fault=int(fault),run=int(run),**met(pack['y'][take],pack[key][take])))
frame=pd.DataFrame(rows);frame.to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
macro=[]
for label in labels:
    for subset in ['known','unseen']:
        sub=frame[(frame.panel=='testing')&(frame.level=='fault')&(frame.key==label['key'])&(frame.subset==subset)]
        macro.append(dict(**label,subset=subset,macro_rmse=float(sub.rmse.mean()),worst_fault_rmse=float(sub.rmse.max())))
frame[(frame.panel=='testing')&(frame.level=='fault')].pivot(index='fault',columns='key',values='rmse').to_csv(OUT/'all_fault_rmse.csv',encoding='utf-8-sig')
save('evaluation.json',dict(selected=t['selected_including_zero'],nonzero=t['nonzero_selected'],labels=labels,
    aggregate=[r for r in rows if r['level']=='aggregate'],macro=macro,selection_replays=replays,
    warning='Nonzero diagnostic rows are not replacements for selections including zero; no target-based selection.'))
print('EVALUATION COMPLETE',flush=True)
