# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
from common_a import *
import time,random,hashlib
if (OUT/'protocol.json').exists():raise SystemExit('Protocol exists: inspect before recovery; no overwrite.')
assert json.loads((OUT/'checks.json').read_text(encoding='utf-8'))['passed']
basis_result=json.loads((OUT/'basis_result.json').read_text(encoding='utf-8'));basis=np.load(OUT/'basis.npz')
rank=basis_result['chosen_rank'];qs={k:torch.tensor(basis[k]) for k in ['random','quality']};qs['global']=None
assert sha(OUT/'basis.npz')==basis_result['basis_sha256']
norm=np.load(ROB/'normal_minmax.npz');lo=norm['x_low'];span=norm['x_range'];yl=float(norm['y_low']);ys=float(norm['y_range'])
with np.load(DATA) as d:
    x=torch.tensor((d['X_train'].astype('float32')-lo)/span);y=torch.tensor((d['Y_train'].astype('float32').ravel()-yl)/ys)
    groups=d['M_train'].astype(int);vx=torch.tensor((d['X_val'].astype('float32')-lo)/span)
    vy=(d['Y_val'].astype('float32').ravel()-yl)/ys;vg=d['M_val'].astype(int)
old=json.loads((ROB/'training_complete.json').read_text(encoding='utf-8'))
baseline=next(s for s in old['selected'] if s['rule']=='mean' and s['method']=='2D_GDRO')
old_rec=next(s for s in old['records'] if s['name']==baseline['name'])
ctrl=TCN_Baseline(input_dim=33,hidden_dim=64)
ctrl.load_state_dict(torch.load(ROB/baseline['name']/'mean.pt',map_location='cpu',weights_only=True))
assert abs(base.mse(base.infer(ctrl,vx),vy)-baseline['score'])<1e-10
sources=[DATA,ROB/'normal_minmax.npz',ROB/'training_complete.json',ROB/'testing_predictions.npz',ROB/'known_predictions.npz',ROB/baseline['name']/'mean.pt',ROB/baseline['name']/'worst.pt',OUT/'basis.npz']
hashes={str(f):sha(f) for f in sources}
configs=[dict(kind=k,strength=s,name=f'{k}_lambda{s:g}') for k in ['global','random','quality'] for s in [1.,10.]]
save('protocol.json',dict(seed=42,configs=configs,baseline=baseline,rank=rank,dimension=231,
    quality_definition='PLS source-trained x_rotations span, rank selected using source validation only; no target-variable identities hardcoded',
    random_definition='Gaussian orthonormal basis, same protected rank8 if selected, fixed seed20260914; exact rank from basis_result',
    penalty='Mean ||J_f (I-QQ^T)||^2 divided by penalized dimension; global Q empty; complete TCN prediction derivative, last7x33 active input coordinates.',
    regularizer_sampling='Each group randomly selects6 of its current42 samples (or6 of last7); 18 samples per step, same sample RNG across all variants.',
    training=dict(lr=.0005,eta=.01,weight_decay=.0001,optimizer='Adam',clip=1,max_epochs=30,patience=10,batch_per_group=42,device='cpu',threads=2,
        orders='default_rng(42000+epoch) group permutations, matches baseline',regularizer_rng='default_rng(62000+epoch)',
        target='normal training MinMax X/y, no clipping; normal/F1/F10 Run1-25; source selection26-32'),
    selection=dict(primary='Minimum pooled source validation MSE over strengths and epochs, lambda0 existing baseline included; ties prefer lambda0',
        secondary='Minimum worst source group MSE over same histories; early stop still primary; lambda0 included',
        report='After all fits, all strengths and selections frozen; known33-40 and all Testing backgrounds0..20 Run1-3'),
    limitations='One training seed, one random subspace, limited strengths, linear source PLS direction is not causal or guaranteed invariant. Prior target outcomes informed research question; development study only.',
    no_repeat='Existing zero-penalty 2D-GDRO reused, not retrained.',hashes=hashes))
sizes=torch.full((3,),11725.);records=[]
for cfg in configs:
    folder=OUT/cfg['name'];folder.mkdir();random.seed(42);np.random.seed(42);torch.manual_seed(42)
    m=TCN_Baseline(input_dim=33,hidden_dim=64)
    init=hashlib.sha256(b''.join(t.numpy().tobytes() for t in m.state_dict().values())).hexdigest();assert init==old_rec['initial_hash']
    opt=torch.optim.Adam(m.parameters(),lr=.0005,weight_decay=.0001);log_alpha=torch.full((3,),-np.log(3))
    q=qs[cfg['kind']];best=float('inf');best_worst=float('inf');bad=0;history=[];start=time.time()
    for ep in range(1,31):
        m.train();rng=np.random.default_rng(42000+ep);reg_rng=np.random.default_rng(62000+ep)
        orders=[rng.permutation(np.flatnonzero(groups==k)) for k in range(3)]
        sse=0.;reg_sum=0.
        for i in range(0,11725,42):
            ids=[order[i:i+42] for order in orders];idx=np.concatenate(ids);g=torch.tensor(groups[idx]);opt.zero_grad(set_to_none=True)
            pred=m(x[idx]).ravel();errors=(pred-y[idx]).square()
            loss,log_alpha,ess,risks=robust_loss(errors,g,log_alpha,'2D_GDRO',.01,sizes)
            reg_ids=np.concatenate([reg_rng.choice(a,6,replace=False) for a in ids])
            xr=x[reg_ids].detach().clone().requires_grad_(True)
            penalty=sensitivity(m,xr,q);total=loss+cfg['strength']*penalty
            assert torch.isfinite(total);total.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
            sse+=float(errors.detach().sum());reg_sum+=float(penalty.detach())
        p=base.infer(m,vx);gv=[base.mse(p[vg==k],vy[vg==k]) for k in range(3)];val=float(np.mean(gv));worst=max(gv)
        history.append(dict(epoch=ep,train_mse=sse/len(x),penalty_mean=reg_sum/280,weighted_penalty_mean=cfg['strength']*reg_sum/280,
            val_mse=val,val_worst=worst,val_groups=gv,alpha=log_alpha.exp().tolist(),seconds=time.time()-start))
        if val<best:best=val;best_ep=ep;bad=0;torch.save(m.state_dict(),folder/'mean.pt')
        else:bad+=1
        if worst<best_worst:best_worst=worst;worst_ep=ep;torch.save(m.state_dict(),folder/'worst.pt')
        (folder/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
        print(cfg['name'],ep,'val',round(val,8),'penalty',round(reg_sum/280,8),flush=True)
        if bad>=10:break
    rec=dict(**cfg,mean_score=best,mean_epoch=best_ep,worst_score=best_worst,worst_epoch=worst_ep,epochs_run=len(history),initial_hash=init,
        hashes={k:sha(folder/(k+'.pt')) for k in ['mean','worst']})
    (folder/'result.json').write_text(json.dumps(rec,indent=2),encoding='utf-8');records.append(rec)
    save('progress.json',dict(completed=len(records),total=6,last=rec))
selected=[];nonzero=[]
for rule in ['mean','worst']:
    for kind in ['global','random','quality']:
        candidates=[r for r in records if r['kind']==kind];winner=min(candidates,key=lambda r:r[rule+'_score'])
        pick=dict(kind=kind,rule=rule,name=winner['name'],strength=winner['strength'],score=winner[rule+'_score'],epoch=winner[rule+'_epoch'],hash=winner['hashes'][rule],source='new')
        nonzero.append(pick)
        if old_rec[rule+'_score']<=pick['score']:
            pick=dict(kind=kind,rule=rule,name=old_rec['name'],strength=0,score=old_rec[rule+'_score'],epoch=old_rec[rule+'_epoch'],hash=old_rec['hashes'][rule],source='old')
        selected.append(pick)
assert all(sha(Path(f))==h for f,h in hashes.items())
save('training_complete.json',dict(records=records,selected_including_zero=selected,nonzero_selected=nonzero,
    old_baseline_record=old_rec,all_initializations_match=True,old_sources_unchanged=True,target_outcomes_used_for_selection=False))
print('ALL TRAINING COMPLETE',flush=True)
