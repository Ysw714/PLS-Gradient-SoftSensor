# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
from common_strength import *
import random,hashlib,time
if (OUT/'training_complete.json').exists():raise SystemExit('Training complete; no repeat.')
p=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
norm=np.load(ROB/'normal_minmax.npz');lo=norm['x_low'];span=norm['x_range'];yl=float(norm['y_low']);ys=float(norm['y_range'])
with np.load(DATA) as d:
    x=torch.tensor((d['X_train'].astype('float32')-lo)/span);y=torch.tensor((d['Y_train'].astype('float32').ravel()-yl)/ys)
    groups=d['M_train'].astype(int);vx=torch.tensor((d['X_val'].astype('float32')-lo)/span)
    vy=(d['Y_val'].astype('float32').ravel()-yl)/ys;vg=d['M_val'].astype(int)
b=np.load(OLD/'basis.npz');qs={k:torch.tensor(b[k]) for k in ['quality','random']};qs['global']=None
records=[];sizes=torch.full((3,),11725.)
for seed in p['seeds_train']:
    initial=None
    for kind,strength in [(k,l) for k in p['kinds'] for l in p['new_strengths']]:
        folder=OUT/f'{kind}_{seed}_lambda{strength:g}'
        if folder.exists():raise SystemExit('Partial/completed folder exists; inspect before recovery.')
        folder.mkdir();random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        m=TCN_Baseline(input_dim=33,hidden_dim=64);digest=hashlib.sha256(b''.join(v.numpy().tobytes() for v in m.state_dict().values())).hexdigest()
        if initial is None:initial=digest
        assert initial==digest
        opt=torch.optim.Adam(m.parameters(),lr=.0005,weight_decay=.0001);log_alpha=torch.full((3,),-np.log(3))
        history=[];best=float('inf');best_worst=float('inf');bad=0;start=time.time()
        for ep in range(1,31):
            m.train();rng=np.random.default_rng(seed*1000+ep);rrng=np.random.default_rng(seed*1000+20000+ep)
            orders=[rng.permutation(np.flatnonzero(groups==k)) for k in range(3)];sse=0.;regsum=0.
            for i in range(0,11725,42):
                ids=[v[i:i+42] for v in orders];idx=np.concatenate(ids);g=torch.tensor(groups[idx]);opt.zero_grad(set_to_none=True)
                errors=(m(x[idx]).ravel()-y[idx]).square();loss,log_alpha,_,_=robust_loss(errors,g,log_alpha,'2D_GDRO',.01,sizes)
                if kind=='baseline':penalty=torch.tensor(0.)
                else:
                    reg_idx=np.concatenate([rrng.choice(a,6,replace=False) for a in ids]);xr=x[reg_idx].detach().clone().requires_grad_(True)
                    penalty=sensitivity(m,xr,qs[kind])
                total=loss+strength*penalty;assert torch.isfinite(total);total.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
                sse+=float(errors.detach().sum());regsum+=float(penalty.detach())
            z=base.infer(m,vx);gv=[base.mse(z[vg==k],vy[vg==k]) for k in range(3)];val=float(np.mean(gv));worst=max(gv)
            history.append(dict(epoch=ep,train_mse=sse/len(x),penalty=regsum/280,val_mse=val,val_worst=worst,val_groups=gv,alpha=log_alpha.exp().tolist(),seconds=time.time()-start))
            if val<best:best=val;best_ep=ep;bad=0;torch.save(m.state_dict(),folder/'mean.pt')
            else:bad+=1
            if worst<best_worst:best_worst=worst;worst_ep=ep;torch.save(m.state_dict(),folder/'worst.pt')
            (folder/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
            print(kind,seed,strength,ep,'val',round(val,8),flush=True)
            if bad>=10:break
        rec=dict(seed=seed,kind=kind,strength=strength,folder=str(folder),initial_hash=digest,mean_score=best,mean_epoch=best_ep,worst_score=best_worst,worst_epoch=worst_ep,epochs_run=len(history),hashes={k:sha(folder/(k+'.pt')) for k in ['mean','worst']})
        (folder/'result.json').write_text(json.dumps(rec,indent=2),encoding='utf-8');records.append(rec)
        save('progress.json',dict(completed=len(records),total=12,last=rec))

combined=[dict(r,strength=0. if r['kind']=='baseline' else 1.) for r in p['reuse']]+records
selected=[]
for seed in p['seeds_train']:
    for rule in ['mean','worst']:
        for kind in p['kinds']:
            candidates=[r for r in combined if r['seed']==seed and r['kind'] in ['baseline',kind]]
            winner=min(candidates,key=lambda r:(r[rule+'_score'],r['strength']))
            selected.append(dict(seed=seed,rule=rule,method=kind,chosen_kind=winner['kind'],strength=winner['strength'],folder=winner['folder'],score=winner[rule+'_score']))
assert len(records)==12
assert all(sha(Path(f))==h for f,h in p['hashes'].items())
save('training_complete.json',dict(records=combined,new_fits=12,selected=selected,original_files_unchanged=True))
print('ALL TRAINING COMPLETE',flush=True)
