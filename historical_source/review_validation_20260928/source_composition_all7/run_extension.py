# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Frozen S1/S2 seed extension. Reuse source transforms and historical models."""
from pathlib import Path
import sys,time,json
sys.dont_write_bytecode=True
O=Path(__file__).resolve().parent;W=O.parents[1];BASE=W/'source_composition_20260919'
sys.path.insert(0,str(BASE))
from common import np,torch,model,state_hash,read,sha,infer,mse,energy,robust_loss
NEW_SEEDS=[43,44,48,49]
ALL_SEEDS=list(range(43,50))
SETS={'S1':[0,1,11],'S2':[0,2,10]}

def save(p,obj):
    p=Path(p);temp=p.with_suffix(p.suffix+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');temp.replace(p)

def check():
    p=read(O/'protocol.json')
    assert torch.__version__==p['runtime']['torch'] and np.__version__==p['runtime']['numpy']
    assert all(sha(f)==h for f,h in p['hashes'].items())
    assert time.time()-p['start_unix']<p['wall_cap_seconds']
    return p

def prepare():
    assert not (O/'protocol.json').exists()
    old=read(BASE/'protocol.json');assert read(BASE/'verification.json')['passed']
    assert torch.__version__==old['runtime']['torch'] and np.__version__==old['runtime']['numpy']
    paths=[Path(__file__),BASE/'common.py',BASE/'train.py',BASE/'protocol.json',BASE/'results.json',BASE/'trajectory_mse.npz',
           W/'experiment_backbone_fit_v1/backbones.py',W/'experiment_robust_tcn_v1/objectives.py',
           W/'experiment_unseen33_v1/scalers.npz',W/'final_erm_221_230_v1/rows.npz',
           W/'review_validation_20260928/external_comparison_v1/main/comparison_cubes.npz']
    checks=[]
    for name in SETS:
        folder=BASE/name;prepared=read(folder/'prepared.json')
        assert sha(folder/'source_data.npz')==prepared['source_data_sha256']
        assert sha(folder/'transforms.npz')==prepared['transforms_sha256']
        with np.load(folder/'source_data.npz') as z:
            vx=torch.tensor(z['val_x']);vy=z['val_y']
            assert z['fit_x'].shape==(35175,32,33) and vx.shape==(9849,32,33)
            assert np.array_equal(np.bincount(z['fit_group']),[11725]*3)
        with np.load(folder/'transforms.npz') as z:
            for k in ['pls','pca']:
                q=torch.tensor(z[k]);assert q.shape==(231,8)
                torch.testing.assert_close(q.T@q,torch.eye(8),atol=1e-6,rtol=1e-5)
                m=model(43);x=vx[:4].clone().requires_grad_(True)
                e=energy(m,x,q,True);g=torch.autograd.grad(m(x).sum(),x,create_graph=True)[0]
                assert g[:,:-7].abs().max()==0
                gg=g[:,-7:].reshape(4,231);alternative=(gg.square().sum(1)-(gg@q).square().sum(1))/223
                torch.testing.assert_close(e,alternative,rtol=1e-5,atol=1e-8)
                e.mean().backward();assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
        history=read(folder/'source_frozen.json')
        oldrow=next(r for r in history['records'] if r['seed']==45 and r['kind']=='erm')
        m=model(45);assert state_hash(m)==oldrow['initial_hash']
        assert sha(folder/oldrow['key']/'mean.pt')==oldrow['checkpoint_sha256']
        m.load_state_dict(torch.load(folder/oldrow['key']/'mean.pt',weights_only=True,map_location='cpu'))
        replay=mse(infer(m,vx),vy);assert abs(replay-oldrow['source_mse'])<1e-10
        checks.append({'setting':name,'existing_ERM_source_replay_difference':replay-oldrow['source_mse'],
                       'source_shapes_basis_projection_and_second_derivatives_passed':True})
        paths += [folder/n for n in ['prepared.json','source_frozen.json','source_data.npz','transforms.npz']]
        paths += [folder/r['key']/n for r in history['records'] for n in ['mean.pt','result.json']]
        (O/name).mkdir(exist_ok=True)
    initials={}
    for seed in NEW_SEEDS:
        name='seed_extension_43_44' if seed in [43,44] else 'seed_extension'
        reference=W/'review_validation_20260928'/name/f'erm_s{seed}_l0/result.json'
        initials[str(seed)]=state_hash(model(seed));assert initials[str(seed)]==read(reference)['initial_hash']
        paths.append(reference)
    schedule={}
    configs=[('erm',0.)]+[(kind,l) for kind in ['pls','pca'] for l in [.1,1.,10.]]
    for name in SETS:
        schedule[name]={str(s):[configs[i] for i in np.random.default_rng(2026092800+s).permutation(7)] for s in NEW_SEEDS}
    save(O/'protocol.json',{'new_seeds':NEW_SEEDS,'all_seeds':ALL_SEEDS,'historical_seeds':[45,46,47],
        'settings':SETS,'schedule':schedule,'new_fits':56,'max_epochs':30,'patience':10,'max_new_epochs':1680,
        'wall_cap_seconds':14400,'start_unix':time.time(),'runtime':old['runtime'],'initial_hashes':initials,
        'unchanged':'original source_data, preprocessing, rank8 PLS/PCA bases, Adam0.0005/wd0.0001/clip1,42/group; paired shuffle and6/group regularizer subsampling; true labels',
        'selection':'source best MSE epoch; perseed ERM sourceMSE+SEM of7 paired sourceRuns; min own gradient energy within budget, allow ERM fallback; source-only before target inference',
        'primary_target_faults':old['primary_target_faults'],'target_runs':list(range(221,231)),
        'units':'recorded XMEAS35 original percentage points; own-known cost within each setting; do not mix with standardized main table',
        'report':'old3/additional4/all7 separately; all3 source settings all7 seeds, all three methods ERM/PLS/PCA. No target-based seed/config exclusion.',
        'stopping':'exact56 newfits, no extra source sets, lambdas, rank, methods or seeds. Errors/cap preserve partial artifacts; no silent restart.',
        'preflight':checks,'hashes':{str(p):sha(p) for p in paths}})
    print('FROZEN56;SOURCE PREFLIGHT PASSED',flush=True)

def train(name,seed):
    p=check();assert name in SETS and seed in NEW_SEEDS
    folder=O/name;assert not (folder/f'completed_{seed}.json').exists()
    with np.load(BASE/name/'source_data.npz') as d:
        x=torch.tensor(d['fit_x']);y=torch.tensor(d['fit_y']);bg=d['fit_group']
        vx=torch.tensor(d['val_x']);vy=d['val_y'];vg=d['val_group']
    with np.load(BASE/name/'transforms.npz') as d:q={k:torch.tensor(d[k]) for k in ['pls','pca']}
    rows=[]
    for kind,strength in p['schedule'][name][str(seed)]:
        key=f'{kind}_{seed}_l{strength:g}';dest=folder/key;assert not dest.exists();dest.mkdir()
        m=model(seed);initial=state_hash(m);assert initial==p['initial_hashes'][str(seed)]
        opt=torch.optim.Adam(m.parameters(),lr=.0005,weight_decay=.0001)
        alpha=torch.full((3,),-np.log(3));sizes=torch.full((3,),11725.)
        best=float('inf');bad=0;history=[];started=time.time()
        for ep in range(1,31):
            assert time.time()-p['start_unix']<p['wall_cap_seconds']
            m.train();rng=np.random.default_rng(seed*1000+ep);rrng=np.random.default_rng(seed*1000+20000+ep)
            orders=[rng.permutation(np.flatnonzero(bg==j)) for j in range(3)]
            sse=0.;regsum=0.;steps=0
            for i in range(0,11725,42):
                ids=[a[i:i+42] for a in orders];idx=np.concatenate(ids);opt.zero_grad(set_to_none=True)
                errors=(m(x[idx]).ravel()-y[idx]).square()
                loss,alpha,_,_=robust_loss(errors,torch.tensor(bg[idx]),alpha,'ERM',.01,sizes)
                reg=torch.tensor(0.)
                if strength:
                    ri=np.concatenate([rrng.choice(a,6,replace=False) for a in ids])
                    reg=energy(m,x[ri].clone().requires_grad_(True),q[kind],True).mean()
                total=loss+strength*reg;assert torch.isfinite(total);total.backward()
                assert torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),1));opt.step()
                sse+=float(errors.detach().sum());regsum+=float(reg.detach());steps+=1
            pred=infer(m,vx);val=float(np.mean([mse(pred[vg==j],vy[vg==j]) for j in range(3)]))
            if val<best:best,best_ep,bad=val,ep,0;torch.save(m.state_dict(),dest/'mean.pt')
            else:bad+=1
            history.append({'epoch':ep,'val_mse':val,'train_mse':sse/len(x),'penalty':regsum/steps,'seconds':time.time()-started})
            save(dest/'history.json',history)
            torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'epoch':ep,'best':best,'bad':bad},dest/'last_training_state.pt')
            if ep%10==0:print('PROGRESS',name,seed,kind,strength,ep,flush=True)
            if bad>=10:break
        m.load_state_dict(torch.load(dest/'mean.pt',weights_only=True,map_location='cpu'));pred=infer(m,vx)
        assert abs(mse(pred,vy)-best)<1e-10
        runs=np.stack([((pred[vg==j].astype(float)-vy[vg==j].astype(float)).reshape(7,469)**2).mean(1) for j in range(3)]).mean(0)
        energies={}
        for basis in (['pls','pca'] if kind=='erm' else [kind]):
            parts=[energy(m,vx[i:i+128].clone().requires_grad_(True),q[basis]).detach().numpy() for i in range(0,len(vx),128)]
            energies[basis]=float(np.concatenate(parts).astype(float).mean())
        row={'setting':name,'key':key,'seed':seed,'kind':kind,'strength':strength,'folder':str(dest),
            'source_mse':best,'run_mse':runs.tolist(),'energies':energies,'best_epoch':best_ep,
            'epochs_run':len(history),'initial_hash':initial,'checkpoint_sha256':sha(dest/'mean.pt')}
        np.savez_compressed(dest/'source_predictions.npz',prediction=pred);save(dest/'result.json',row);rows.append(row)
        print('FIT_COMPLETE',name,seed,kind,strength,len(rows),flush=True)
    assert all(sha(f)==h for f,h in p['hashes'].items())
    save(folder/f'completed_{seed}.json',{'records':rows,'target_accessed':False})

def select():
    p=check();assert not (O/'source_frozen.json').exists()
    output={}
    for name in SETS:
        rows=[r for seed in NEW_SEEDS for r in read(O/name/f'completed_{seed}.json')['records']];assert len(rows)==28
        with np.load(BASE/name/'source_data.npz') as z:vx=torch.tensor(z['val_x']);vy=z['val_y']
        choices=[]
        for r in rows:
            dest=Path(r['folder']);assert sha(dest/'mean.pt')==r['checkpoint_sha256']
            assert min(read(dest/'history.json'),key=lambda h:h['val_mse'])['epoch']==r['best_epoch']
            m=model(r['seed']);m.load_state_dict(torch.load(dest/'mean.pt',weights_only=True,map_location='cpu'))
            pred=infer(m,vx);assert abs(mse(pred,vy)-r['source_mse'])<1e-10
            with np.load(dest/'source_predictions.npz') as z:np.testing.assert_allclose(pred,z['prediction'],atol=1e-7,rtol=0)
        for seed in NEW_SEEDS:
            base=next(r for r in rows if r['seed']==seed and r['kind']=='erm')
            bound=base['source_mse']+float(np.std(base['run_mse'],ddof=1)/np.sqrt(7))
            for kind in ['pls','pca']:
                opts=[r for r in rows if r['seed']==seed and r['kind'] in ['erm',kind]]
                valid=[r for r in opts if r['source_mse']<=bound+1e-15]
                win=min(valid,key=lambda r:(r['energies'][kind],r['source_mse'],r['strength']))
                minimum=min(opts,key=lambda r:(r['source_mse'],r['strength']))
                choices.append({'seed':seed,'kind':kind,'key':win['key'],'strength':win['strength'],
                    'minimum_key':minimum['key'],'bound':bound,'eligible':[r['key'] for r in valid]})
        output[name]={'records':rows,'choices':choices}
    assert sum(r['epochs_run'] for s in output.values() for r in s['records'])<=1680
    save(O/'source_frozen.json',{'complete':True,'settings':output,'new_fits':56,'target_accessed':False,
        'protocol_sha256':sha(O/'protocol.json'),'frozen_unix':time.time()})
    print('SOURCE_FROZEN56',flush=True)

if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='select':select()
    else:
        for seed in map(int,sys.argv[2:]):train(sys.argv[1],seed)
