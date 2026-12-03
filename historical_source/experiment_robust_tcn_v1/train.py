# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Predeclared source-only tuning of ERM/GDRO/2D-GDRO on one common TCN."""
import sys,json,random,time
from pathlib import Path
sys.dont_write_bytecode=True
OUT=Path(__file__).resolve().parent;P=OUT.parent/'experiment_unseen33_v1'
sys.path.insert(0,str(P))
import common as base
from common import np,torch,TCN_Baseline,DATA,sha
from objectives import robust_loss
def save(name,obj):(OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def predict(m,x):return base.infer(m,x)
if (OUT/'protocol.json').exists():raise SystemExit('Existing protocol: inspect before recovery; do not overwrite.')
assert json.loads((OUT/'objective_checks.json').read_text())['passed']
with np.load(DATA) as d:
    raw=d['X_train'].astype('float32');yt=d['Y_train'].astype('float32').ravel();groups=d['M_train'].astype(int)
    normal=raw[groups==0];lo=normal.min((0,1));span=normal.max((0,1))-lo
    yl=float(yt[groups==0].min());ys=float(np.ptp(yt[groups==0]));assert (span>0).all() and ys>0
    x=torch.tensor((raw-lo)/span);y=torch.tensor((yt-yl)/ys)
    vx=torch.tensor((d['X_val'].astype('float32')-lo)/span)
    vy=(d['Y_val'].astype('float32').ravel()-yl)/ys;vg=d['M_val'].astype(int)
assert x.shape==(35175,32,33) and np.array_equal(np.bincount(groups),[11725]*3)
np.savez(OUT/'normal_minmax.npz',x_low=lo,x_range=span,y_low=yl,y_range=ys)
configs=[]
for method in ['ERM','GDRO','2D_GDRO']:
    for lr in [.0001,.0005]:
        for eta in ([0.] if method=='ERM' else [.01,.1]):
            configs.append(dict(name=f'{method}_lr{lr:g}_eta{eta:g}',method=method,lr=lr,eta=eta))
sources=[DATA,P/'testing_rows.npz',P/'testing_file_predictions.npz',OUT.parent/'reading_four_20260914/provided_fulltexts/GDRO.txt',base.SNAP/'models/baseline_tcn.py',base.SNAP/'models/embedding.py']
hashes={str(f):sha(f) for f in sources}
protocol=dict(seed=42,configs=configs,model='TCN hidden64, two causal layers; input33, window32; output recordedXMEAS35',
    task='Train Normal/Fault1/Fault10 Run1-25; source selection Run26-32; original known report33-40 plus Testing files faults0..20 Run1-3',
    normalization='Normal training windows min/max for all X and observed Y labels. No clipping. Same scaling for all methods.',
    training=dict(device='cpu',threads=2,max_epochs=30,patience=10,optimizer='Adam',weight_decay=.0001,clip=1,batch_per_group=42,steps_per_epoch=280,
        batches='Each source group independently shuffled via default_rng(42000+epoch); 42 samples/group then7/group; every sample once/epoch.',
        loss='Squared error in normal-minmax units',group_sizes=[11725]*3,C=1.,alpha_initial=[1/3]*3),
    selections=dict(primary='Lowest source pooled mean MSE across checkpoints and grid, tie first',secondary='Lowest worst source group MSE over same candidate histories; early stop still primary',
        target_labels='Not loaded or used until all fits and selections frozen'),
    formulas=dict(groupDRO='r_k=mean(loss_k); log_alpha <- log_softmax(log_alpha + eta*(r_k+C/sqrt(Nk))); minimize sum alpha_k*r_k',
        twoD='p_i=softmax(detached loss within source group); r_k=sum p_i*loss_i; same alpha update; p and alpha detached for model step',
        ambiguity='Paper E[w]=1 vs Eq10 sum(w)=1 resolved as density w=n*p so mean(w*loss)=sum(p*loss). No extra division by batch count. Algorithm adaptation, not verified author code or exact inner maximization.'),
    limitations='One seed, fixed three source groups rather than paper9fold; different target/backbone/data. Limited source-only tuning; source MSE may not identify best unseen model. No universal method failure claim.',
    no_repeat='Prior ERM was standardized/unbalanced batch128/patience5; new ERM uses common minmax/balanced batch126/patience10 and is a necessary new protocol control.',hashes=hashes,torch=torch.__version__,numpy=np.__version__)
save('protocol.json',protocol)
sizes=torch.full((3,),11725.);records=[];initial_hash=None
for cfg in configs:
    name=cfg['name'];folder=OUT/name;folder.mkdir()
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    m=TCN_Baseline(input_dim=33,hidden_dim=64)
    state_hash=__import__('hashlib').sha256(b''.join(v.numpy().tobytes() for v in m.state_dict().values())).hexdigest()
    if initial_hash is None:initial_hash=state_hash
    assert state_hash==initial_hash
    opt=torch.optim.Adam(m.parameters(),lr=cfg['lr'],weight_decay=.0001)
    log_alpha=torch.full((3,),-np.log(3));history=[];best=float('inf');best_worst=float('inf');bad=0;start=time.time()
    for ep in range(1,31):
        m.train();rng=np.random.default_rng(42000+ep)
        orders=[rng.permutation(np.flatnonzero(groups==k)) for k in range(3)]
        sse=0.;ess_sum=np.zeros(3);risk_sum=np.zeros(3)
        for i in range(0,11725,42):
            idx=np.concatenate([order[i:i+42] for order in orders]);g=torch.tensor(groups[idx]);opt.zero_grad(set_to_none=True)
            z=m(x[idx]).ravel();errors=(z-y[idx]).square()
            loss,log_alpha,ess,risks=robust_loss(errors,g,log_alpha,cfg['method'],cfg['eta'],sizes)
            assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
            sse+=float(errors.detach().sum());ess_sum+=ess.numpy();risk_sum+=risks.numpy()
        z=predict(m,vx);gv=[base.mse(z[vg==k],vy[vg==k]) for k in range(3)];score=float(np.mean(gv));worst=max(gv)
        row=dict(epoch=ep,train_mse=sse/len(x),val_mse=score,val_worst=worst,val_groups=gv,alpha=log_alpha.exp().tolist(),
            sample_ess_fraction=(ess_sum/280).tolist(),weighted_risk=(risk_sum/280).tolist(),seconds=time.time()-start)
        history.append(row)
        if score<best:
            best=score;best_ep=ep;bad=0;torch.save(m.state_dict(),folder/'mean.pt')
        else:bad+=1
        if worst<best_worst:
            best_worst=worst;worst_ep=ep;torch.save(m.state_dict(),folder/'worst.pt')
        (folder/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
        print(name,ep,'val',round(score,8),'alpha',[round(a,3) for a in row['alpha']],flush=True)
        if bad>=10:break
    rec=dict(**cfg,epochs_run=len(history),mean_score=best,mean_epoch=best_ep,worst_score=best_worst,worst_epoch=worst_ep,
        initial_hash=state_hash,hashes={kind:sha(folder/f'{kind}.pt') for kind in ['mean','worst']})
    (folder/'result.json').write_text(json.dumps(rec,indent=2),encoding='utf-8');records.append(rec)
    save('progress.json',dict(completed=len(records),total=len(configs),last=rec))
selected=[]
for rule in ['mean','worst']:
    for method in ['ERM','GDRO','2D_GDRO']:
        candidates=[v for v in records if v['method']==method];winner=min(candidates,key=lambda v:v[rule+'_score'])
        selected.append(dict(rule=rule,method=method,name=winner['name'],epoch=winner[rule+'_epoch'],score=winner[rule+'_score'],checkpoint_sha256=winner['hashes'][rule]))
assert all(sha(Path(f))==h for f,h in hashes.items())
save('training_complete.json',dict(records=records,selected=selected,all_initializations_identical=True,source_files_unchanged=True,test_arrays_opened=False))
print('ALL TRAINING COMPLETE',flush=True)
