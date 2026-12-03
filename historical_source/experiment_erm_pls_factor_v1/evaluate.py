# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Source selection then development-set four-cell comparisons; no confirmation access."""
from train import OUT,WORK,Path,torch,np,read,sha,seed_model,infer,load_source,mse,save,basis

def main():
    assert not (OUT/'source_frozen.json').exists()
    p=read(OUT/'protocol.json');assert all(sha(f)==h for f,h in p['hashes'].items())
    _,_,_,vx,vy,vg,_,_=load_source();q=basis();details=[];choices=[]
    old=read(WORK/'experiment_pipeline_confirm_v1/source_selection.json')
    for seed in p['seeds']:
        for rel,field in [(f'experiment_gdro_kl_budget_v1/baseline_{seed}','source_mse'),
                          (f'experiment_pipeline_confirm_v1/quality_{seed}_lambda10','mean_score')]:
            folder=WORK/rel;m=seed_model('tcn7',seed)
            m.load_state_dict(torch.load(folder/'mean.pt',weights_only=True,map_location='cpu'))
            assert abs(mse(infer(m,vx),vy)-read(folder/'result.json')[field])<1e-8
    for seed in p['seeds']:
        records=read(OUT/f'completed_{seed}.json')['records'];assert len(records)==4
        each=[]
        for r in records:
            folder=Path(r['folder']);assert sha(folder/'mean.pt')==r['checkpoint_sha256']
            m=seed_model('tcn7',seed);m.load_state_dict(torch.load(folder/'mean.pt',weights_only=True,map_location='cpu'))
            z=infer(m,vx)
            with np.load(folder/'source_predictions.npz') as d:np.testing.assert_allclose(z,d['prediction'],atol=1e-7,rtol=0)
            assert abs(mse(z,vy)-r['source_mse'])<1e-12
            assert min(read(folder/'history.json'),key=lambda a:a['val_mse'])['epoch']==r['best_epoch']
            energies=[]
            for i in range(0,len(vx),128):
                x=vx[i:i+128].clone().requires_grad_(True)
                g=torch.autograd.grad(m(x).sum(),x)[0][:,-7:,:].reshape(len(x),231)
                residual=g-(g@q)@q.T
                energies.append((residual.square().sum(1)/223).detach().numpy())
            run_mse=np.stack([((z[vg==k].astype(float)-vy[vg==k].astype(float)).reshape(7,469)**2).mean(1) for k in range(3)]).mean(0)
            each.append({**r,'key':f's{seed}_erm_l{r["strength"]:g}','run_mse':run_mse.tolist(),
                         'sensitivity':float(np.concatenate(energies).astype(float).mean())})
        b=next(r for r in each if r['strength']==0)
        bound=b['source_mse']+float(np.std(b['run_mse'],ddof=1)/np.sqrt(7))
        eligible=[r for r in each if r['source_mse']<=bound+1e-15]
        chosen=min(eligible,key=lambda r:(r['sensitivity'],r['source_mse'],r['strength']))
        minimum=min(each,key=lambda r:(r['source_mse'],r['strength']))
        choices.append({'seed':seed,'budget_key':chosen['key'],'strength':chosen['strength'],'bound':bound,
                        'minimum_key':minimum['key'],'minimum_strength':minimum['strength'],
                        'eligible':[r['key'] for r in eligible]})
        details.extend(each)
        assert next(r for r in old['selected'] if r['seed']==seed and r['method']=='quality' and r['rule']=='budget')['strength']==10
    save(OUT/'source_frozen.json',{'details':details,'choices':choices,'target_not_yet_read':True,'evaluator_sha256':sha(__file__)})
    with np.load(WORK/'experiment_pipeline_confirm_v1/confirmation_rows.npz') as d:
        raw=d['x'];pack={k:d[k][:,31:].ravel() for k in ['y','fault','run','sample']}
    assert set(np.unique(pack['run']))==set(range(201,211))
    with np.load(WORK/'experiment_gdro_kl_budget_v1/predictions.npz') as d:
        for k in pack:np.testing.assert_array_equal(pack[k],d[k])
        for seed in p['seeds']:
            pack[f's{seed}_gdro']=d[f's{seed}_baseline']
            pack[f's{seed}_gdro_pls']=d[f's{seed}_pls']
    with np.load(WORK/'experiment_robust_tcn_v1/normal_minmax.npz') as d:lo,span,yl,ys=d['x_low'],d['x_range'],float(d['y_low']),float(d['y_range'])
    required={r['budget_key'] for r in choices}|{f's{s}_erm_l{l}' for s in p['seeds'] for l in [0,10]}
    for r in details:
        if r['key'] not in required:continue
        m=seed_model('tcn7',r['seed']);m.load_state_dict(torch.load(Path(r['folder'])/'mean.pt',weights_only=True,map_location='cpu'));chunks=[]
        for a in raw:
            a=(a-lo)/span;w=np.lib.stride_tricks.sliding_window_view(a,32,axis=0).transpose(0,2,1).copy()
            chunks.append(infer(m,torch.tensor(w))*ys+yl)
        pack[r['key']]=np.concatenate(chunks);print('SCORED',r['key'],flush=True)
    rows=[];cubes={};methods=['erm','erm_pls_budget','erm_pls_fixed10','gdro','gdro_pls']
    for method in methods:
        cubes[method]=[]
        for seed in p['seeds']:
            key=(next(r['budget_key'] for r in choices if r['seed']==seed) if method=='erm_pls_budget' else
                 f's{seed}_erm_l10' if method=='erm_pls_fixed10' else f's{seed}_erm_l0' if method=='erm' else f's{seed}_{method}')
            e=pack[key].astype(float)-pack['y'].astype(float);assert np.isfinite(e).all()
            cubes[method].append((e.reshape(21,10,929)**2).mean(2))
            known=np.isin(pack['fault'],[0,1,10])
            rows.append({'seed':seed,'method':method,**{sub:float(np.sqrt(np.mean(e[mask]**2))) for sub,mask in [('known',known),('unseen',~known)]}})
    means={m:{sub:float(np.mean([r[sub] for r in rows if r['method']==m])) for sub in ['known','unseen']} for m in methods}
    cubes={k:np.stack(v) for k,v in cubes.items()};interaction={}
    for sub,mask in [('known',np.isin(np.arange(21),[0,1,10])),('unseen',~np.isin(np.arange(21),[0,1,10]))]:
        # Difference-in-differences on MSE, not RMSE percentage gains.
        delta=cubes['gdro_pls']-cubes['gdro']-cubes['erm_pls_fixed10']+cubes['erm']
        interaction[sub]={'per_seed':delta[:,mask,:].mean((1,2)).tolist(),'mean':float(delta[:,mask,:].mean())}
    comparisons={}
    for other in ['erm','erm_pls_budget','erm_pls_fixed10','gdro']:
        comparisons[other]={'full_unseen_gain_pct':100*(1-means['gdro_pls']['unseen']/means[other]['unseen']),
                            'full_known_cost_pct':100*(means['gdro_pls']['known']/means[other]['known']-1)}
    np.savez_compressed(OUT/'predictions.npz',**pack);np.savez_compressed(OUT/'trajectory_mse.npz',**cubes)
    assert all(sha(f)==h for f,h in p['hashes'].items())
    save(OUT/'results.json',{'means':means,'rows':rows,'comparisons':comparisons,'fixed10_MSE_interaction':interaction,
         'new_fits':12,'new_target_runs':0,'confirmation211_220_accessed':False,'target_inferences':len(required),
         'limits':'Retrospective development-set experiment, fixed optimizer/source composition/PLS rank. Old 2D+PLS trained in prior runtime; source replays and same-runtime baseline checks support reuse but do not establish identical cross-version training.',
         'original_files_unchanged':True})
    print(means,comparisons,interaction,flush=True)
if __name__=='__main__':main()
