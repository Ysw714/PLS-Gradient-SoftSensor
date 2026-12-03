# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Freeze new candidate selection and matching using source data only."""
from train import *

def source_energies(model,vx,qs,qreal):
    packs={str(q):[] for q in qs};full=[];parallel=[]
    for i in range(0,len(vx),128):
        x=vx[i:i+128].clone().requires_grad_(True)
        g=torch.autograd.grad(model(x).sum(),x)[0]
        assert g[:,:-7].abs().max()==0
        g=g[:,-7:].reshape(len(x),231)
        full.append(g.square().mean(1).detach().numpy())
        parallel.append((g@qreal).square().sum(1).detach().numpy())
        for qid,q in qs.items():
            residual=g-(g@q)@q.T
            packs[str(qid)].append((residual.square().sum(1)/223).detach().numpy())
    return {'full':float(np.concatenate(full).astype(float).mean()),'real_PLS_parallel_energy':float(np.concatenate(parallel).astype(float).mean()),'sensitivities':{k:float(np.concatenate(v).astype(float).mean()) for k,v in packs.items()}}

def main():
    assert not (O/'source_frozen.json').exists()
    p=read(O/'protocol.json');assert all(sha(f)==h for f,h in p['hashes'].items())
    completed=[read(O/f'completed_{seed}.json') for seed in [45,46,47]]
    new=[r for c in completed for r in c['records']];assert len(new)==27
    _,_,_,vx,vy,vg,ys,_=load_source()
    originals=read(W/'experiment_erm_pls_factor_v1/source_frozen.json')
    oldaudit=read(W/'tcn_pls_attribution_20260919/source_frozen.json');old={r['key']:r for r in oldaudit['records']}
    with np.load(W/'experiment_directional_a_v1/basis.npz') as z:qreal=torch.tensor(z['quality'])
    rows=[];baselines={};start=time.time()
    for seed in [45,46,47]:
        b=old[f's{seed}_erm_l0'];m=seed_model('tcn7',seed)
        m.load_state_dict(torch.load(Path(b['folder'])/'mean.pt',weights_only=True,map_location='cpu'))
        e=source_energies(m,vx,{qid:basis(qid) for qid in QS},qreal)
        assert abs(e['full']-b['common_full_gradient_energy'])<1e-10
        baselines[str(seed)]={**b,**e}
    for r in new:
        folder=Path(r['folder']);assert sha(folder/'mean.pt')==r['checkpoint_sha256']
        assert min(read(folder/'history.json'),key=lambda h:h['val_mse'])['epoch']==r['best_epoch']
        m=seed_model('tcn7',r['seed']);m.load_state_dict(torch.load(folder/'mean.pt',weights_only=True,map_location='cpu'))
        pred=infer(m,vx)
        with np.load(folder/'source_predictions.npz') as z:np.testing.assert_allclose(pred,z['prediction'],rtol=0,atol=1e-7)
        assert abs(mse(pred,vy)-r['source_mse'])<1e-12
        e=source_energies(m,vx,{r['qid']:basis(r['qid'])},qreal)
        base=baselines[str(r['seed'])]
        choice=next(c for c in originals['choices'] if c['seed']==r['seed'])
        row={**r,**e,'sensitivity':e['sensitivities'][str(r['qid'])],'source_cost_pct':100*(np.sqrt(r['source_mse']/base['source_mse'])-1),'full_gradient_suppression_pct':100*(1-e['full']/base['full']),'eligible':r['source_mse']<=choice['bound']+1e-15}
        rows.append(row);save(O/'source_partial.json',rows)
        print('SOURCE_AUDIT',len(rows),r['key'],flush=True)
    choices=[];pairs=[];required=set()
    for qid in QS:
        for seed in [45,46,47]:
            b=baselines[str(seed)];candidates=[r for r in rows if r['seed']==seed and r['qid']==qid]
            base={**b,'sensitivity':b['sensitivities'][str(qid)],'eligible':True}
            bound=next(c for c in originals['choices'] if c['seed']==seed)['bound']
            assert abs(bound-(b['source_mse']+np.std(b['run_mse'],ddof=1)/np.sqrt(7)))<1e-12
            selected=min([base]+[r for r in candidates if r['eligible']],key=lambda r:(r['sensitivity'],r['source_mse'],r['strength']))
            fixed=next(r for r in candidates if r['strength']==10)
            choices.append({'qid':qid,'seed':seed,'budget_key':selected['key'],'strength':selected['strength'],'fixed10_key':fixed['key'],'bound':bound,'eligible':[r['key'] for r in [base]+candidates if r['eligible']]})
            required.update([selected['key'],fixed['key']])
            anchor=old[f's{seed}_erm_l10'];checks=[]
            for r in candidates:
                dc=r['source_cost_pct']-anchor['source_cost_pct'];dh=r['full_gradient_suppression_pct']-anchor['full_gradient_suppression_pct']
                checks.append({'key':r['key'],'cost_gap_pp':dc,'suppression_gap_pp':dh,'eligible':bool(r['eligible'] and abs(dc)<=.1 and abs(dh)<=5),'distance':(dc/.1)**2+(dh/5)**2,'strength':r['strength']})
            ok=[c for c in checks if c['eligible']];match=min(ok,key=lambda r:(r['distance'],r['strength']))['key'] if ok else None
            pairs.append({'qid':qid,'seed':seed,'anchor':anchor['key'],'matched':match,'candidates':checks})
            if match:required.add(match)
    assert all(sha(f)==h for f,h in p['hashes'].items())
    save(O/'source_frozen.json',{'complete':True,'records':rows,'baselines':baselines,'choices':choices,'matched_pairs':pairs,'required_target_keys':sorted(required),'target_accessed':False,'seconds':time.time()-start,'protocol_sha256':sha(O/'protocol.json')})
    print('SOURCE_FROZEN',len(required),'required models',sum(p['matched'] is not None for p in pairs),'matches',flush=True)
if __name__=='__main__':main()
