# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""One frozen extension: seeds48/49, 40 fits, no adaptive expansion."""
from pathlib import Path
import sys,time,json
sys.dont_write_bytecode=True
O=Path(__file__).resolve().parent;W=O.parents[1]
sys.path.insert(0,str(W/'experiment_backbone_fit_v1'))
from run import torch,np,read,sha,seed_model,state_hash,load_source,infer,mse
from objectives import robust_loss
sys.path.insert(0,str(W/'experiment_directional_a_v1'))
from common_a import sensitivity
sys.path.insert(0,str(W/'experiment_gdro_kl_budget_v1'))
from experiment import risk_loss
KINDS=['pls','pca','global','q1','q2','q3']
def save(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def basis(kind):
    if kind in ['erm','gdro','global']:return None
    if kind=='pls':path=W/'experiment_directional_a_v1/basis.npz';key='quality'
    elif kind=='pca':path=W/'experiment_pca_control_v1/basis.npz';key='pca'
    else:path=W/f'方向证据盘点_20260922/run_pairing_precheck/basis_{2026092200+int(kind[1])}.npz';key='q_float32'
    with np.load(path) as z:return torch.tensor(z[key])
def prepare():
    assert not (O/'protocol.json').exists()
    old=read(W/'experiment_erm_pls_factor_v1/protocol.json');assert torch.__version__==old['runtime']['torch'] and np.__version__==old['runtime']['numpy']
    e=torch.linspace(.01,.8,126,requires_grad=True);grp=torch.arange(3).repeat_interleave(42);alpha=torch.full((3,),-np.log(3));sizes=torch.full((3,),11725.)
    a,aa,*_=robust_loss(e,grp,alpha,'2D_GDRO',.01,sizes);b,bb,*_=risk_loss(e,grp,alpha,'baseline',1.)
    torch.testing.assert_close(a,b);torch.testing.assert_close(aa,bb)
    torch.testing.assert_close(torch.autograd.grad(a,e,retain_graph=True)[0],torch.autograd.grad(b,e)[0])
    for kind in KINDS:
        q=basis(kind)
        if q is not None:torch.testing.assert_close(q.T@q,torch.eye(8),atol=1e-6,rtol=1e-5)
    files=[Path(__file__),W/'experiment_backbone_fit_v1/run.py',W/'experiment_backbone_fit_v1/backbones.py',W/'experiment_robust_tcn_v1/objectives.py',W/'experiment_gdro_kl_budget_v1/experiment.py',W/'experiment_gdro_kl_budget_v1/weights.py',W/'experiment_directional_a_v1/common_a.py',W/'experiment_directional_a_v1/basis.npz',W/'experiment_pca_control_v1/basis.npz',W/'experiment_robust_tcn_v1/normal_minmax.npz',Path('<LOCAL_PATH>')]
    files += [W/f'方向证据盘点_20260922/run_pairing_precheck/basis_{q}.npz' for q in [2026092201,2026092202,2026092203]]
    configs=[('erm',0.),('gdro',0.)]+[(k,l) for k in KINDS for l in [.1,1.,10.]]
    orders={str(s):[configs[i] for i in np.random.default_rng(2026092800+s).permutation(20)] for s in [48,49]}
    save(O/'protocol.json',{'date':'2026-09-28','new_seeds':[48,49],'historical_seeds':[45,46,47],'seed_scan':'no48/49 in workspace top-level protocol seed lists; not exhaustive across outside projects','configs':orders,'fits':40,'max_epochs':30,'max_total_epochs':1200,'training_wall_cap_seconds':28800,'patience':10,'matched_setup':'historical TCN7, source0/1/10 Run1-25/26-32, original scaling/rank8, true labels throughout, same initialization/shuffles/penalty subsampling within seed','selection':'source MSE best epoch; per-new-seed ERM mean+SEM bound, min own energy for each direction with baseline fallback; no selection across nullQ. GDRO fixed T1 eta.01 C1 and source MSE epoch.','target_plan':'both exposed221-230 and231-240; original3, added2, pooled5 separately. Score frozen union of budget-selected, fixed10 and source-matched checkpoints. No target tuning.','matching':{'cost_gap_pp':.1,'suppression_gap_pp':5.,'distance':'(dC/.1)^2+(dH/5)^2'},'statistical_scope':'descriptive seed paired differences, no guaranteed sufficiency of5; Run bootstrap fixed models only; crossed Q and seed not independent15 replicates','stopping':'exact40fits; no seed rejection based on score, no extra lambda/rank/Q/source/method. Stop at cap/error with partial record.','runtime':old['runtime'],'initial_hashes':{str(s):state_hash(seed_model('tcn7',s)) for s in [48,49]},'hashes':{str(p):sha(p) for p in files}})
    save(O/'clock.json',{'start':time.time()});print('FROZEN40',flush=True)
def train(seed,half):
    p=read(O/'protocol.json');assert seed in [48,49] and half in [0,1]
    assert not (O/f'completed_{seed}_{half}.json').exists()
    assert all(sha(f)==h for f,h in p['hashes'].items())
    assert torch.__version__==p['runtime']['torch'] and np.__version__==p['runtime']['numpy']
    x,y,bg,vx,vy,vg,ys,_=load_source();clock=read(O/'clock.json')['start'];records=[]
    for kind,strength in p['configs'][str(seed)][half*10:(half+1)*10]:
        folder=O/f'{kind}_s{seed}_l{strength:g}';assert not folder.exists();folder.mkdir();q=basis(kind)
        m=seed_model('tcn7',seed);assert state_hash(m)==p['initial_hashes'][str(seed)]
        opt=torch.optim.Adam(m.parameters(),lr=.0005,weight_decay=.0001);alpha=torch.full((3,),-np.log(3));sizes=torch.full((3,),11725.)
        best,bad,history,start=float('inf'),0,[],time.time()
        for epoch in range(1,31):
            assert time.time()-clock<=28800,'training time cap reached'
            m.train();rng=np.random.default_rng(seed*1000+epoch);rrng=np.random.default_rng(seed*1000+20000+epoch)
            orders=[rng.permutation(np.flatnonzero(bg==k)) for k in range(3)];sse=0.;regsum=0.
            for i in range(0,11725,42):
                ids=[a[i:i+42] for a in orders];idx=np.concatenate(ids);opt.zero_grad(set_to_none=True);errors=(m(x[idx]).ravel()-y[idx]).square()
                if kind=='gdro':loss,alpha,*_=risk_loss(errors,torch.tensor(bg[idx]),alpha,'baseline',1.)
                else:loss,alpha,*_=robust_loss(errors,torch.tensor(bg[idx]),alpha,'ERM',.01,sizes)
                penalty=torch.tensor(0.)
                if strength:
                    ri=np.concatenate([rrng.choice(a,6,replace=False) for a in ids]);penalty=sensitivity(m,x[ri].detach().clone().requires_grad_(True),q)
                total=loss+strength*penalty;assert torch.isfinite(total);total.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
                sse+=float(errors.detach().sum());regsum+=float(penalty.detach())
            z=infer(m,vx);val=float(np.mean([mse(z[vg==k],vy[vg==k]) for k in range(3)]))
            history.append({'epoch':epoch,'val_mse':val,'train_mse':sse/len(x),'penalty':regsum/280,'seconds':time.time()-start})
            if val<best:best,best_epoch,bad=val,epoch,0;torch.save(m.state_dict(),folder/'mean.pt')
            else:bad+=1
            save(folder/'history.json',history);torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch,'best':best,'bad':bad,'alpha':alpha},folder/'last_state.pt')
            if epoch%10==0:print('PROGRESS',seed,half,kind,strength,epoch,flush=True)
            if bad>=10:break
        m.load_state_dict(torch.load(folder/'mean.pt',weights_only=True,map_location='cpu'));z=infer(m,vx);assert abs(mse(z,vy)-best)<1e-12
        np.savez_compressed(folder/'source_predictions.npz',prediction=z)
        r={'seed':seed,'kind':kind,'strength':strength,'folder':str(folder),'key':folder.name,'source_mse':best,'best_epoch':best_epoch,'epochs_run':len(history),'checkpoint_sha256':sha(folder/'mean.pt'),'initial_hash':p['initial_hashes'][str(seed)]}
        save(folder/'result.json',r);records.append(r);print('FIT_COMPLETE',seed,half,kind,strength,len(records),flush=True)
    save(O/f'completed_{seed}_{half}.json',{'records':records,'new_fits':10,'target_access':False})
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:train(int(sys.argv[1]),int(sys.argv[2]))
