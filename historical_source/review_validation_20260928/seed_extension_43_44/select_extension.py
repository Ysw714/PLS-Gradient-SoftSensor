# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Source-only choices and common-energy matching for new seeds."""
from train_extension import *
def main():
    assert not (O/'source_frozen.json').exists();p=read(O/'protocol.json')
    allrecords=[r for seed in [43,44] for h in [0,1] for r in read(O/f'completed_{seed}_{h}.json')['records']];assert len(allrecords)==40
    _,_,_,vx,vy,vg,_,_=load_source();rows=[]
    qreal=basis('pls')
    for r in allrecords:
        folder=Path(r['folder']);assert sha(folder/'mean.pt')==r['checkpoint_sha256']
        model=seed_model('tcn7',r['seed']);model.load_state_dict(torch.load(folder/'mean.pt',weights_only=True,map_location='cpu'))
        pred=infer(model,vx)
        with np.load(folder/'source_predictions.npz') as z:np.testing.assert_allclose(pred,z['prediction'],rtol=0,atol=1e-7)
        assert abs(mse(pred,vy)-r['source_mse'])<1e-12
        assert min(read(folder/'history.json'),key=lambda h:h['val_mse'])['epoch']==r['best_epoch']
        qs={k:basis(k) for k in KINDS} if r['kind']=='erm' else {r['kind']:basis(r['kind'])}
        energy={k:[] for k in qs};tot=[];par=[];perp=[]
        for i in range(0,len(vx),128):
            x=vx[i:i+128].clone().requires_grad_(True);g=torch.autograd.grad(model(x).sum(),x)[0]
            assert g[:,:-7].abs().max()==0;g=g[:,-7:].reshape(len(x),231)
            tot.append(g.square().mean(1).detach().numpy());par.append((g@qreal).square().sum(1).detach().numpy());perp.append((g-(g@qreal)@qreal.T).square().sum(1).detach().numpy())
            for k,q in qs.items():
                residual=g if q is None else g-(g@q)@q.T;den=231 if q is None else 223
                energy[k].append((residual.square().sum(1)/den).detach().numpy())
        runmse=np.stack([((pred[vg==k].astype(float)-vy[vg==k].astype(float)).reshape(7,469)**2).mean(1) for k in range(3)]).mean(0)
        row={**r,'run_mse':runmse.tolist(),'full_energy':float(np.concatenate(tot).astype(float).mean()),'real_pls_parallel_energy':float(np.concatenate(par).astype(float).mean()),'real_pls_perp_energy':float(np.concatenate(perp).astype(float).mean()),'sensitivities':{k:float(np.concatenate(a).astype(float).mean()) for k,a in energy.items()}}
        assert np.isclose(231*row['full_energy'],row['real_pls_parallel_energy']+row['real_pls_perp_energy'],rtol=1e-5)
        rows.append(row);save(O/'source_partial.json',rows);print('SOURCE',len(rows),r['key'],flush=True)
    choices=[];pairs=[];required=set();policies={k:{} for k in ['erm','gdro']+KINDS}
    for seed in [43,44]:
        base=next(r for r in rows if r['seed']==seed and r['kind']=='erm');bound=base['source_mse']+np.std(base['run_mse'],ddof=1)/7**.5
        for r in [v for v in rows if v['seed']==seed]:
            r['source_cost_pct']=100*((r['source_mse']/base['source_mse'])**.5-1);r['suppression_pct']=100*(1-r['full_energy']/base['full_energy']);r['eligible']=r['source_mse']<=bound+1e-15
        for method in ['erm','gdro']:
            record=next(r for r in rows if r['seed']==seed and r['kind']==method);policies[method][str(seed)]=record['key'];required.add(record['key'])
        for kind in KINDS:
            options=[base]+[r for r in rows if r['seed']==seed and r['kind']==kind]
            chosen=min([r for r in options if r['eligible']],key=lambda r:(r['sensitivities'][kind],r['source_mse'],r['strength']))
            fixed=next(r for r in options if r['strength']==10)
            minimum=min(options,key=lambda r:(r['source_mse'],r['strength']))
            choices.append({'seed':seed,'kind':kind,'budget_key':chosen['key'],'selected_lambda':chosen['strength'],'fixed10_key':fixed['key'],'minimum_key':minimum['key'],'bound':float(bound)})
            policies[kind][str(seed)]=chosen['key'];required.update([chosen['key'],fixed['key']])
        anchor=next(r for r in rows if r['key']==policies['pls'][str(seed)])
        for kind in ['pca','global','q1','q2','q3']:
            candidates=[]
            for r in [v for v in rows if v['seed']==seed and v['kind']==kind]:
                dc=r['source_cost_pct']-anchor['source_cost_pct'];dh=r['suppression_pct']-anchor['suppression_pct']
                candidates.append({'key':r['key'],'cost_gap_pp':dc,'suppression_gap_pp':dh,'eligible':bool(r['eligible'] and abs(dc)<=.1 and abs(dh)<=5),'distance':(dc/.1)**2+(dh/5)**2,'strength':r['strength']})
            ok=[r for r in candidates if r['eligible']];match=min(ok,key=lambda r:(r['distance'],r['strength']))['key'] if ok else None
            pairs.append({'seed':seed,'kind':kind,'anchor':anchor['key'],'matched':match,'candidates':candidates})
            if match:required.add(match)
    assert all(sha(f)==h for f,h in p['hashes'].items())
    save(O/'source_frozen.json',{'complete':True,'records':rows,'choices':choices,'policies':policies,'pairs':pairs,'required_target_keys':sorted(required),'target_accessed':False,'protocol_sha256':sha(O/'protocol.json')})
    print('FROZEN_SELECTION',len(required),'models',flush=True)
if __name__=='__main__':main()
