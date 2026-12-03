# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
from common_strength import *
import pandas as pd
assert not (OUT/'evaluation.json').exists()
t=json.loads((OUT/'training_complete.json').read_text(encoding='utf-8'))
p=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
norm=np.load(ROB/'normal_minmax.npz');lo=norm['x_low'];span=norm['x_range'];yl=float(norm['y_low']);ys=float(norm['y_range'])
with np.load(DATA) as d:
    vx=torch.tensor((d['X_val'].astype('float32')-lo)/span)
    vy=(d['Y_val'].astype('float32').ravel()-yl)/ys;vg=d['M_val'].astype(int)
with np.load(PREV/'predictions.npz') as d:
    pack={k:d[k] for k in ['y','fault','run','sample']}
    reused={k:d[k] for k in d.files if k.startswith(('s43_','s44_'))}
with np.load(PREV/'confirmation_rows.npz') as d: tx=d['x']
q=torch.tensor(np.load(OLD/'basis.npz')['quality'])
assert torch.allclose(q.T@q,torch.eye(8),atol=1e-6)
rng=np.random.default_rng(20260918)
ids=np.concatenate([rng.choice(np.flatnonzero(vg==g),96,replace=False) for g in range(3)])
z=torch.tensor(rng.normal(size=(len(ids),231)),dtype=torch.float32)
parallel=(z@q)@q.T;complement=z-parallel
directions={k:a/a.norm(dim=1,keepdim=True) for k,a in [('parallel',parallel),('complement',complement)]}
np.savez(OUT/'diagnostic_inputs.npz',ids=ids,**{k:v.numpy() for k,v in directions.items()})
rows=[];diagnostics=[];source_pack=dict(y=vy,group=vg);replays=[]
def key(r,rule):return f"s{r['seed']}_{r['kind']}_l{r['strength']:g}_{rule}"
def metrics(y,z):
    e=np.asarray(z,dtype=float)-np.asarray(y,dtype=float)
    return dict(n=len(e),mse=float(np.mean(e**2)),rmse=float(np.mean(e**2)**.5),bias=float(e.mean()))
for r in t['records']:
    for rule in ['mean','worst']:
        k=key(r,rule);f=Path(r['folder'])/(rule+'.pt');assert sha(f)==r['hashes'][rule]
        m=TCN_Baseline(input_dim=33,hidden_dim=64);m.load_state_dict(torch.load(f,map_location='cpu',weights_only=True));m.eval()
        vp=base.infer(m,vx);gm=[base.mse(vp[vg==g],vy[vg==g]) for g in range(3)]
        score=float(np.mean(gm)) if rule=='mean' else max(gm)
        assert abs(score-r[rule+'_score'])<1e-10
        source_pack[k]=vp;replays.append(dict(key=k,score=score))
        if r['strength'] in [0.,1.]: pred=reused[f"s{r['seed']}_{rule}_{r['kind']}"]
        else:
            chunks=[]
            for a in tx:
                w=np.lib.stride_tricks.sliding_window_view((a-lo)/span,32,axis=0).transpose(0,2,1).copy()
                chunks.append(base.infer(m,torch.tensor(w))*ys+yl)
            pred=np.concatenate(chunks)
        assert pred.shape==pack['y'].shape and np.isfinite(pred).all();pack[k]=pred
        meta=dict(key=k,seed=r['seed'],kind=r['kind'],strength=r['strength'],rule=rule,source_mse=float(np.mean(gm)))
        for subset,mask in [('known',np.isin(pack['fault'],[0,1,10])),('unseen',~np.isin(pack['fault'],[0,1,10]))]:
            rows.append(dict(**meta,level='aggregate',subset=subset,fault=-1,run=-1,**metrics(pack['y'][mask],pred[mask])))
        for fault in range(21):
            mask=pack['fault']==fault
            rows.append(dict(**meta,level='fault',subset='known' if fault in [0,1,10] else 'unseen',fault=fault,run=-1,**metrics(pack['y'][mask],pred[mask])))
            for run in range(101,111):
                take=mask&(pack['run']==run)
                rows.append(dict(**meta,level='run',subset='known' if fault in [0,1,10] else 'unseen',fault=fault,run=run,**metrics(pack['y'][take],pred[take])))
        if rule=='mean':
            energies=[]
            for i in range(0,len(vx),128):
                a=vx[i:i+128].clone().requires_grad_(True)
                grad=torch.autograd.grad(m(a).sum(),a)[0][:,-7:,:].reshape(len(a),231)
                par=(grad@q)@q.T;comp=grad-par
                en=torch.stack([grad.square().sum(1),par.square().sum(1),comp.square().sum(1)],1).detach().numpy()
                np.testing.assert_allclose(en[:,0],en[:,1]+en[:,2],rtol=1e-5,atol=1e-7)
                energies.append(en)
            en=np.concatenate(energies);means=en.mean(0)
            diag=dict(**meta,gradient_total=float(means[0]),gradient_parallel=float(means[1]),gradient_complement=float(means[2]),gradient_total_per_dim=float(means[0]/231),finite_difference=[])
            probe=vx[ids].clone().requires_grad_(True)
            probe_grad=torch.autograd.grad(m(probe).sum(),probe)[0][:,-7:,:].reshape(len(ids),231).detach()
            for name,direction in directions.items():
                delta=torch.zeros_like(vx[ids]);delta[:,-7:,:]=direction.reshape(-1,7,33)
                analytic=(probe_grad*direction).sum(1).numpy()
                for radius in [.001,.01]:
                    plus=base.infer(m,vx[ids]+radius*delta);minus=base.infer(m,vx[ids]-radius*delta)
                    derivative=(plus-minus)/(2*radius)
                    diag['finite_difference'].append(dict(direction=name,radius=radius,mean_abs_derivative=float(np.abs(derivative).mean()),rms_derivative=float(np.mean(derivative**2)**.5),mean_abs_symmetric_change=float(np.abs(plus-minus).mean()/2),analytic_rms=float(np.mean(analytic**2)**.5),difference_rms=float(np.mean((derivative-analytic)**2)**.5)))
            diagnostics.append(diag)
        print('EVALUATED',k,flush=True)
frame=pd.DataFrame(rows);frame.to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
np.savez_compressed(OUT/'predictions.npz',**pack);np.savez_compressed(OUT/'source_predictions.npz',**source_pack)
pipeline=[]
for selected in t['selected']:
    r=next(r for r in t['records'] if r['folder']==selected['folder'])
    k=key(r,selected['rule'])
    for subset in ['known','unseen']:
        item=next(v for v in rows if v['key']==k and v['level']=='aggregate' and v['subset']==subset)
        pipeline.append(dict(**selected,subset=subset,rmse=item['rmse'],key=k))
assert all(sha(Path(f))==h for f,h in p['hashes'].items())
save('evaluation.json',dict(aggregate=[r for r in rows if r['level']=='aggregate'],pipeline=pipeline,diagnostics=diagnostics,source_replays=replays,original_files_unchanged=True,
    caveat='Target trajectories previously examined; developmental strength study. Gradient measured in fixed source-normalized input/output units. Finite differences are local sensitivity diagnostics without new physical labels. No exact sensitivity matching or causal proof.'))
print('EVALUATION COMPLETE',flush=True)
