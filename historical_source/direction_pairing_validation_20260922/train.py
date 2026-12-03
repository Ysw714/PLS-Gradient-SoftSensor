# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Frozen 3-Q x 3-seed x 3-strength source-only verification batch."""
import sys,time,json
from pathlib import Path
sys.dont_write_bytecode=True
O=Path(__file__).resolve().parent;W=O.parent
sys.path.insert(0,str(W/'experiment_backbone_fit_v1'))
from run import torch,np,read,sha,seed_model,state_hash,load_source,infer,mse
from objectives import robust_loss
sys.path.insert(0,str(W/'experiment_directional_a_v1'))
from common_a import sensitivity
QROOT=W/'方向证据盘点_20260922/run_pairing_precheck'
QS=[2026092201,2026092202,2026092203]
def save(p,d):
    Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def basis(qid):
    with np.load(QROOT/f'basis_{qid}.npz') as d:return torch.tensor(d['q_float32'])
def prepare():
    assert not (O/'protocol.json').exists()
    historical=read(W/'experiment_erm_pls_factor_v1/protocol.json')
    files=[Path(__file__),QROOT/'results.json',QROOT/'protocol.json',W/'experiment_erm_pls_factor_v1/source_frozen.json',W/'tcn_pls_attribution_20260919/source_frozen.json',W/'experiment_robust_tcn_v1/normal_minmax.npz',W/'experiment_backbone_fit_v1/run.py',W/'experiment_backbone_fit_v1/backbones.py',W/'experiment_robust_tcn_v1/objectives.py',W/'experiment_directional_a_v1/common_a.py',Path('<LOCAL_PATH>')]
    files += [QROOT/f'basis_{q}.npz' for q in QS]
    for seed in [45,46,47]:
        for strength in [0,10]:files += [W/f'experiment_erm_pls_factor_v1/erm_{seed}_lambda{strength}'/n for n in ['mean.pt','result.json','source_predictions.npz']]
    hashes={str(p):sha(p) for p in files}
    _,_,_,vx,vy,_,_,_=load_source();checks=[]
    for seed in [45,46,47]:
        m=seed_model('tcn7',seed)
        assert state_hash(m)==read(W/f'experiment_erm_pls_factor_v1/erm_{seed}_lambda0/result.json')['initial_hash']
        for strength in [0,10]:
            folder=W/f'experiment_erm_pls_factor_v1/erm_{seed}_lambda{strength}'
            m.load_state_dict(torch.load(folder/'mean.pt',weights_only=True,map_location='cpu'))
            pred=infer(m,vx)
            with np.load(folder/'source_predictions.npz') as d:delta=float(np.max(np.abs(pred-d['prediction'])))
            assert delta<=1e-7
            assert abs(mse(pred,vy)-read(folder/'result.json')['source_mse'])<1e-10
            checks.append({'seed':seed,'strength':strength,'max_source_replay_difference':delta})
    assert torch.__version__==historical['runtime']['torch']
    assert np.__version__==historical['runtime']['numpy']
    for qid in QS:
        q=basis(qid);torch.testing.assert_close(q.T@q,torch.eye(8),atol=1e-6,rtol=1e-5)
    configs=[(q,l) for q in QS for l in [.1,1.,10.]]
    orders={str(seed):[configs[i] for i in np.random.default_rng(20260922+seed).permutation(9)] for seed in [45,46,47]}
    save(O/'protocol.json',{'question':'Does real within-background input-label pairing improve PLS-guided response regularization beyond whole-Run-mismatched PLS?','Q_ids':QS,'train_seeds':[45,46,47],'strengths':[.1,1.,10.],'orders':orders,'new_fit_cap':27,'epoch_cap_per_fit':30,'total_epoch_cap':810,'training_wall_seconds_cap':28800,'training_loss':'Exact historical ERM robust_loss branch + own complement energy /223; true y throughout student training and selection. Only Q changes.','selection':'Each epoch by true source MSE; baseline MSE+1SEM bound, min own complement energy, ties source MSE then smaller lambda; baseline fallback. All three Q reported, never select best Q.','matching':{'C_gap_pp':.1,'H_gap_pp':5.,'distance':'(deltaC/.1)^2+(deltaH/5)^2','no_relaxation':True},'primary_runs':list(range(221,231)),'secondary_runs':list(range(231,241)),'evaluation':'Already exposed; score union of budget-selected, lambda10, and source-matched candidates on BOTH predeclared batches; retain all faults/seeds/Q. Not a new blind test.','reporting':'Primary full source-selected flow; secondary fixed10 and source-strength matched. Pairwise comparisons per Q, crossed seed-Q matrix, Run-paired conditional intervals; no training-level significance claim.','reading_rule':'Descriptive consistent support if real PLS beats null-Q average for all three neural seeds and at least 2/3 null-Q mean comparisons favor real PLS, check both batches; weak/mixed/missing matches remain unresolved.','stop':'No extra Q, seed, lambda, source set or modules after this batch; time cap or errors reported honestly.','runtime':historical['runtime'],'hashes':hashes,'preflight':checks})
    save(O/'training_clock.json',{'start_time':time.time(),'cap_seconds':28800})
    print('PROTOCOL_FROZEN; replay and runtime match',flush=True)
def train(seed):
    p=read(O/'protocol.json');clock=read(O/'training_clock.json')
    assert seed in p['train_seeds'] and not (O/f'completed_{seed}.json').exists()
    assert torch.__version__==p['runtime']['torch'] and np.__version__==p['runtime']['numpy']
    assert all(sha(f)==h for f,h in p['hashes'].items())
    x,y,bg,vx,vy,vg,ys,_=load_source();records=[]
    for qid,strength in p['orders'][str(seed)]:
        folder=O/f'q{qid}_s{seed}_l{strength:g}';assert not folder.exists();folder.mkdir()
        q=basis(qid);m=seed_model('tcn7',seed);initial=state_hash(m)
        assert initial==read(W/f'experiment_erm_pls_factor_v1/erm_{seed}_lambda0/result.json')['initial_hash']
        opt=torch.optim.Adam(m.parameters(),lr=.0005,weight_decay=.0001)
        alpha=torch.full((3,),-np.log(3));sizes=torch.full((3,),11725.)
        best,bad,history,start=float('inf'),0,[],time.time()
        for ep in range(1,31):
            if time.time()-clock['start_time']>clock['cap_seconds']:raise RuntimeError('Frozen total training time cap reached; retain partial state.')
            m.train();rng=np.random.default_rng(seed*1000+ep);rrng=np.random.default_rng(seed*1000+20000+ep)
            orders=[rng.permutation(np.flatnonzero(bg==k)) for k in range(3)];sse=0.;regsum=0.
            for i in range(0,11725,42):
                ids=[a[i:i+42] for a in orders];idx=np.concatenate(ids);opt.zero_grad(set_to_none=True)
                errors=(m(x[idx]).ravel()-y[idx]).square()
                loss,alpha,_,_=robust_loss(errors,torch.tensor(bg[idx]),alpha,'ERM',.01,sizes)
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
            torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'epoch':ep,'best':best,'bad':bad},folder/'last_training_state.pt')
            if ep%5==0:print('PROGRESS',seed,qid,strength,ep,round(time.time()-start,1),flush=True)
            if bad>=10:break
        m.load_state_dict(torch.load(folder/'mean.pt',weights_only=True,map_location='cpu'));z=infer(m,vx)
        assert abs(mse(z,vy)-best)<1e-12
        np.savez_compressed(folder/'source_predictions.npz',prediction=z)
        r={'seed':seed,'qid':qid,'strength':strength,'folder':str(folder),'key':folder.name,'initial_hash':initial,'source_mse':best,'source_rmse':best**.5*ys,'best_epoch':best_epoch,'epochs_run':len(history),'checkpoint_sha256':sha(folder/'mean.pt'),'Q_sha256':sha(QROOT/f'basis_{qid}.npz')}
        save(folder/'result.json',r);records.append(r);print('FIT_COMPLETE',seed,qid,strength,len(records),flush=True)
    save(O/f'completed_{seed}.json',{'records':records,'new_fits':9,'target_access':False})
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:train(int(sys.argv[1]))
