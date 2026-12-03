# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
from common import *

def main(name):
    assert name in SETS;folder=O/name
    assert not (folder/'training_started.json').exists(),'No automatic rerun'
    p=read(O/'protocol.json');a=read(folder/'prepared.json')
    assert sha(folder/'source_data.npz')==a['source_data_sha256'] and sha(folder/'transforms.npz')==a['transforms_sha256']
    assert all(sha(path)==h for path,h in p['hashes'].items())
    save(folder/'training_started.json',{'time':time.time(),'schedule':p['orders'][name],'max_fits':21})
    with np.load(folder/'source_data.npz') as d:
        x=torch.tensor(d['fit_x']);y=torch.tensor(d['fit_y']);bg=d['fit_group']
        vx=torch.tensor(d['val_x']);vy=d['val_y'];vg=d['val_group']
    with np.load(folder/'transforms.npz') as d:q={k:torch.tensor(d[k]) for k in ['pls','pca']}
    rows=[];start=time.perf_counter()
    for seed,kind,strength in p['orders'][name]:
        key=f'{kind}_{seed}_l{strength:g}';dest=folder/key;dest.mkdir()
        m=model(seed);initial=state_hash(m)
        reference=read(W/f'experiment_erm_pls_factor_v1/erm_{seed}_lambda0/result.json')
        assert initial==reference['initial_hash']
        opt=torch.optim.Adam(m.parameters(),lr=.0005,weight_decay=.0001)
        alpha=torch.full((3,),-np.log(3));sizes=torch.full((3,),11725.)
        best=float('inf');bad=0;history=[];fit_start=time.perf_counter()
        for ep in range(1,31):
            m.train();rng=np.random.default_rng(seed*1000+ep);rrng=np.random.default_rng(seed*1000+20000+ep)
            orders=[rng.permutation(np.flatnonzero(bg==j)) for j in range(3)]
            sse=0.;regsum=0.;steps=0
            for i in range(0,11725,42):
                if time.perf_counter()-start>7200:
                    torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'epoch':ep,'batch':i},dest/'budget_stop.pt')
                    save(folder/'budget_stop.json',{'complete':False,'key':key,'completed':len(rows)});return
                ids=[order[i:i+42] for order in orders];idx=np.concatenate(ids);opt.zero_grad(set_to_none=True)
                errors=(m(x[idx]).ravel()-y[idx]).square()
                loss,alpha,_,_=robust_loss(errors,torch.tensor(bg[idx]),alpha,'ERM',.01,sizes)
                reg=torch.tensor(0.)
                if strength:
                    ri=np.concatenate([rrng.choice(a,6,replace=False) for a in ids])
                    reg=energy(m,x[ri].clone().requires_grad_(True),q[kind],True).mean()
                total=loss+strength*reg;assert torch.isfinite(total);total.backward()
                assert torch.isfinite(torch.nn.utils.clip_grad_norm_(m.parameters(),1));opt.step()
                sse+=float(errors.detach().sum());regsum+=float(reg.detach());steps+=1
            pred=infer(m,vx);score=float(np.mean([mse(pred[vg==j],vy[vg==j]) for j in range(3)]))
            if score<best:best,best_ep,bad=score,ep,0;torch.save(m.state_dict(),dest/'mean.pt')
            else:bad+=1
            history.append({'epoch':ep,'val_mse':score,'train_mse':sse/len(x),'penalty':regsum/steps,'seconds':time.perf_counter()-fit_start})
            save(dest/'history.json',history)
            if ep%10==0 or bad>=10:log(folder,name,key,'epoch',ep,'best',best_ep,'total_seconds',round(time.perf_counter()-start))
            if bad>=10:break
        torch.save({'model':m.state_dict(),'optimizer':opt.state_dict(),'epoch':ep,'torch_rng':torch.get_rng_state(),'numpy_state':np.random.get_state(),'python_state':random.getstate()},dest/'last_training_state.pt')
        m.load_state_dict(torch.load(dest/'mean.pt',weights_only=True,map_location='cpu'));pred=infer(m,vx)
        assert abs(mse(pred,vy)-best)<1e-10
        runs=np.stack([((pred[vg==j].astype(float)-vy[vg==j].astype(float)).reshape(7,469)**2).mean(1) for j in range(3)]).mean(0)
        energies={}
        for basis in (['pls','pca'] if kind=='erm' else [kind]):
            parts=[]
            for i in range(0,len(vx),128):parts.append(energy(m,vx[i:i+128].clone().requires_grad_(True),q[basis]).detach().numpy())
            energies[basis]=float(np.concatenate(parts).astype(float).mean())
        row={'key':key,'seed':seed,'kind':kind,'strength':strength,'source_mse':best,'run_mse':runs.tolist(),'energies':energies,
             'best_epoch':best_ep,'epochs_run':ep,'initial_hash':initial,'checkpoint_sha256':sha(dest/'mean.pt'),'seconds':time.perf_counter()-fit_start}
        rows.append(row);np.savez_compressed(dest/'source_predictions.npz',prediction=pred);save(dest/'result.json',row);save(folder/'training_records.json',rows)
        log(folder,'FIT_COMPLETE',name,len(rows),key)
    choices=[]
    for seed in [45,46,47]:
        base=next(r for r in rows if r['seed']==seed and r['kind']=='erm')
        bound=base['source_mse']+float(np.std(base['run_mse'],ddof=1)/np.sqrt(7))
        for kind in ['pls','pca']:
            options=[r for r in rows if r['seed']==seed and r['kind'] in ['erm',kind]]
            eligible=[r for r in options if r['source_mse']<=bound+1e-15]
            chosen=min(eligible,key=lambda r:(r['energies'][kind],r['source_mse'],r['strength']))
            minimum=min(options,key=lambda r:(r['source_mse'],r['strength']))
            choices.append({'seed':seed,'kind':kind,'key':chosen['key'],'strength':chosen['strength'],'minimum_key':minimum['key'],
                'bound':bound,'eligible':[r['key'] for r in eligible]})
    assert len(rows)==21 and all(sha(path)==h for path,h in p['hashes'].items())
    save(folder/'source_frozen.json',{'complete':True,'new_fits':21,'choices':choices,'records':rows,'target_scored':False,'seconds':time.perf_counter()-start})
    log(folder,'SOURCE_FROZEN',name,choices)

if __name__=='__main__':main(sys.argv[1])
