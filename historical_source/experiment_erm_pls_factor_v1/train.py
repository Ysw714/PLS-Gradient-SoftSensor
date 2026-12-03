# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Missing ERM side of the risk-training x PLS comparison. Twelve source-only fits."""
import sys,json,time
from pathlib import Path
sys.dont_write_bytecode=True
OUT=Path(__file__).resolve().parent;WORK=OUT.parent
sys.path.insert(0,str(WORK/'experiment_backbone_fit_v1'))
from run import torch,np,read,sha,seed_model,state_hash,load_source,infer,mse
from objectives import robust_loss
sys.path.insert(0,str(WORK/'experiment_directional_a_v1'))
from common_a import sensitivity
def save(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def basis():
    with np.load(WORK/'experiment_directional_a_v1/basis.npz') as d:return torch.tensor(d['quality'])
def prepare():
    assert not (OUT/'protocol.json').exists()
    hashes={}
    for rel in ['experiment_backbone_fit_v1/run.py','experiment_backbone_fit_v1/backbones.py',
                'experiment_robust_tcn_v1/objectives.py','experiment_robust_tcn_v1/normal_minmax.npz',
                'experiment_directional_a_v1/common_a.py','experiment_directional_a_v1/basis.npz',
                'experiment_pipeline_confirm_v1/source_selection.json','experiment_gdro_kl_budget_v1/predictions.npz',
                'experiment_pipeline_confirm_v1/confirmation_rows.npz','experiment_erm_pls_factor_v1/train.py']:
        hashes[str(WORK/rel)]=sha(WORK/rel)
    data=Path('<LOCAL_PATH>');hashes[str(data)]=sha(data)
    for seed in [45,46,47]:
        for rel in [f'experiment_gdro_kl_budget_v1/baseline_{seed}/mean.pt',f'experiment_pipeline_confirm_v1/quality_{seed}_lambda10/mean.pt']:
            hashes[str(WORK/rel)]=sha(WORK/rel)
    for n in [7,42]:
        e=torch.linspace(.01,1.,3*n,requires_grad=True);g=torch.arange(3).repeat_interleave(n)
        loss,_,_,_=robust_loss(e,g,torch.full((3,),-np.log(3)),'ERM',.01,torch.full((3,),11725.))
        torch.testing.assert_close(loss,e.mean())
        torch.testing.assert_close(torch.autograd.grad(loss,e)[0],torch.full_like(e,1/len(e)))
    q=basis();torch.testing.assert_close(q.T@q,torch.eye(8),atol=1e-6,rtol=1e-5)
    save(OUT/'protocol.json',{'seeds':[45,46,47],'strengths':[0.,.1,1.,10.],'new_fits':12,
        'orders':{str(s):np.random.default_rng(20260915+s).permutation([0.,.1,1.,10.]).tolist() for s in [45,46,47]},
        'question':'Does 2D-GDRO add value to the PLS response-constraint scheme versus ordinary ERM?',
        'matched':'Same TCN7/input33/target/scaling/source splits; initial weights by seed; balanced point batches42/group with seed*1000+epoch; penalty6/group with seed*1000+20000+epoch; Adam lr.0005/wd.0001/clip1/max30/patience10.',
        'main_selection':'Within each risk method separately: baseline source mean+1SEM over7 Run IDs, minimize PLS complement sensitivity among baseline and lambda.1/1/10; tie MSE then strength. 2D side historical source-selected lambda10 reused.',
        'secondary':'Fixed lambda10 four-cell comparison for risk x penalty interaction; each checkpoint epoch still source-MSE selected, not a pure gradient-mechanism causal test. Minimum-source-MSE selections recorded but not added as target search.',
        'target':'Only viewed201-210. No read of confirmation211-220. Freeze all source choices first; score ERM baseline, budget-selected and fixed10 union.',
        'interpretation':'Compare complete scheme vs ERM and ERM+PLS on unseen RMSE and known cost. Report perseed, no significant synergy or universal necessity claim. Interaction reported on MSE scale; negative means more-than-additive error reduction.',
        'stop':'One12fit batch only, no new lr/lambda/rank/rho or seeds. If ERM+PLS matches or beats full method, do not claim 2D is necessary; do not automatically change research model.',
        'checks':{'ERM_value_and_gradient_equal_batch_MSE':True,'PLS_orthonormal':True},
        'runtime':{'torch':torch.__version__,'numpy':np.__version__,'threads':2},'hashes':hashes})
    print('FROZEN_12_ERM_SIDE_FITS',flush=True)
def train(seed):
    p=read(OUT/'protocol.json');assert seed in p['seeds']
    assert not (OUT/f'completed_{seed}.json').exists()
    assert all(sha(path)==h for path,h in p['hashes'].items())
    assert torch.__version__==p['runtime']['torch'] and np.__version__==p['runtime']['numpy']
    x,y,bg,vx,vy,vg,ys,_=load_source();q=basis();records=[]
    for strength in p['orders'][str(seed)]:
        folder=OUT/f'erm_{seed}_lambda{strength:g}';assert not folder.exists();folder.mkdir()
        m=seed_model('tcn7',seed);initial=state_hash(m)
        assert initial==read(WORK/f'experiment_gdro_kl_budget_v1/baseline_{seed}/result.json')['initial_hash']
        opt=torch.optim.Adam(m.parameters(),lr=.0005,weight_decay=.0001)
        alpha=torch.full((3,),-np.log(3));sizes=torch.full((3,),11725.)
        best,bad,history,start=float('inf'),0,[],time.time()
        for ep in range(1,31):
            m.train();rng=np.random.default_rng(seed*1000+ep);rrng=np.random.default_rng(seed*1000+20000+ep)
            orders=[rng.permutation(np.flatnonzero(bg==k)) for k in range(3)];sse=0.;regsum=0.
            for i in range(0,11725,42):
                ids=[a[i:i+42] for a in orders];idx=np.concatenate(ids);opt.zero_grad(set_to_none=True)
                errors=(m(x[idx]).ravel()-y[idx]).square()
                loss,alpha,_,_=robust_loss(errors,torch.tensor(bg[idx]),alpha,'ERM',.01,sizes)
                penalty=torch.tensor(0.)
                if strength:
                    ri=np.concatenate([rrng.choice(a,6,replace=False) for a in ids])
                    penalty=sensitivity(m,x[ri].detach().clone().requires_grad_(True),q)
                total=loss+strength*penalty;assert torch.isfinite(total)
                total.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
                sse+=float(errors.detach().sum());regsum+=float(penalty.detach())
            z=infer(m,vx);val=float(np.mean([mse(z[vg==k],vy[vg==k]) for k in range(3)]))
            history.append({'epoch':ep,'val_mse':val,'train_mse':sse/len(x),'penalty':regsum/280,'seconds':time.time()-start})
            if val<best:best,best_epoch,bad=val,ep,0;torch.save(m.state_dict(),folder/'mean.pt')
            else:bad+=1
            save(folder/'history.json',history)
            if ep%10==0:print(seed,strength,ep,best,flush=True)
            if bad>=10:break
        m.load_state_dict(torch.load(folder/'mean.pt',weights_only=True,map_location='cpu'));z=infer(m,vx)
        assert abs(mse(z,vy)-best)<1e-12
        np.savez_compressed(folder/'source_predictions.npz',prediction=z)
        r={'seed':seed,'strength':strength,'folder':str(folder),'initial_hash':initial,'source_mse':best,'source_rmse':best**.5*ys,
           'best_epoch':best_epoch,'epochs_run':len(history),'checkpoint_sha256':sha(folder/'mean.pt')}
        save(folder/'result.json',r);records.append(r);print('FIT_COMPLETE',seed,strength,flush=True)
    save(OUT/f'completed_{seed}.json',{'records':records,'new_fits':4,'target_access':False})
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:train(int(sys.argv[1]))
