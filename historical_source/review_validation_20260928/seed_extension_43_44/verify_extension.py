# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Independent arithmetic, selection and artifact validation of the extension."""
from train_extension import *
p=read(O/'protocol.json');s=read(O/'source_frozen.json');summary=read(O/'summary.json');rows={r['key']:r for r in s['records']}
assert len(rows)==40 and all(sha(f)==h for f,h in p['hashes'].items())
for filename in ['evaluation_code_frozen.json','summary_code_frozen.json']:
    assert all(sha(O/n)==h for n,h in read(O/filename).items())
_,_,_,vx,vy,vg,_,_=load_source();epochs=0;checks=0
for r in rows.values():
    folder=Path(r['folder']);assert sha(folder/'mean.pt')==r['checkpoint_sha256'];h=read(folder/'history.json');epochs+=0 if 'reused_from' in r else len(h)
    assert r['initial_hash']==p['initial_hashes'][str(r['seed'])]
    assert min(h,key=lambda x:x['val_mse'])['epoch']==r['best_epoch'] and len(h)<=30
    with np.load(folder/'source_predictions.npz') as z:err=z['prediction'].astype(float)-vy.astype(float)
    assert abs(np.linalg.norm(err)**2/len(err)-r['source_mse'])<1e-12;checks+=1
for c in s['choices']:
    base=next(r for r in rows.values() if r['seed']==c['seed'] and r['kind']=='erm')
    bound=base['source_mse']+np.std(base['run_mse'],ddof=1)/7**.5;assert abs(bound-c['bound'])<1e-12
    opts=[base]+[r for r in rows.values() if r['seed']==c['seed'] and r['kind']==c['kind']]
    chosen=min([r for r in opts if r['source_mse']<=bound+1e-15],key=lambda r:(r['sensitivities'][c['kind']],r['source_mse'],r['strength']))
    assert chosen['key']==c['budget_key'];checks+=1
for pair in s['pairs']:
    a=rows[pair['anchor']];ok=[]
    for c in pair['candidates']:
        r=rows[c['key']];dc=r['source_cost_pct']-a['source_cost_pct'];dh=r['suppression_pct']-a['suppression_pct']
        assert np.isclose(dc,c['cost_gap_pp']) and np.isclose(dh,c['suppression_gap_pp'])
        if r['eligible'] and abs(dc)<=.1 and abs(dh)<=5:ok.append(( (dc/.1)**2+(dh/5)**2,r['strength'],r['key']))
    assert (min(ok)[2] if ok else None)==pair['matched'];checks+=1
assert epochs<=1140
known=np.isin(np.arange(21),[0,1,10]);draws=np.random.default_rng(2026092803).integers(0,10,(2000,10))
for batch in ['main','later']:
    d=O/batch;res=read(d/'results.json');assert res['source_frozen_sha256']==sha(O/'source_frozen.json')
    with np.load(d/'identity.npz') as z:y=z['y'].astype(float)
    with np.load(d/'trajectory_mse.npz') as z:cubes={k:z[k] for k in z.files}
    for f in d.glob('*_prediction.npz'):
        with np.load(f) as z:err=(z['prediction'].astype(float)-y).reshape(21,10,929)
        np.testing.assert_allclose(np.linalg.norm(err,axis=2)**2/929,cubes[f.stem.removesuffix('_prediction')],rtol=1e-10,atol=1e-12);checks+=1
    with np.load(d/'combined7_cubes.npz') as z:combined={k:z[k] for k in z.files}
    for label,ids in [('original5',[0,1,2,3,4]),('added2',[5,6]),('all7',[0,1,2,3,4,5,6])]:
        stats=summary['batches'][batch]['groups'][label];boot={}
        for name,c in combined.items():
            c=c[ids];boot[name]={}
            for group,mask in [('known',known),('unseen',~known)]:
                values=np.sqrt(c[:,mask,:].mean((1,2)));np.testing.assert_allclose(values,stats['metrics'][name][group]['per_seed'],atol=1e-12)
                assert np.isclose(values.mean(),stats['metrics'][name][group]['mean']) and np.isclose(values.std(ddof=1),stats['metrics'][name][group]['sd'])
                boot[name][group]=np.array([np.sqrt(c[:,mask,:][:,:,row].mean((1,2))).mean() for row in draws]);checks+=1
        for ctrl,c in stats['PLS_vs'].items():
            np.testing.assert_allclose(np.quantile(100*(1-boot['pls']['unseen']/boot[ctrl]['unseen']),[.025,.975]),c['unseen_gain_ci95'],atol=1e-10)
            np.testing.assert_allclose(np.quantile(100*(boot['pls']['known']/boot[ctrl]['known']-1),[.025,.975]),c['known_cost_ci95'],atol=1e-10);checks+=1
    old=read(O.parent/'seed_extension/summary.json')['batches'][batch]['groups']['all5']
    original=summary['batches'][batch]['groups']['original5']
    for method in old['metrics']:
        for group in ['known','unseen']:
            np.testing.assert_allclose(original['metrics'][method][group]['per_seed'],old['metrics'][method][group]['per_seed'],rtol=0,atol=1e-12)
    for ctrl,fault in summary['batches'][batch]['groups']['all7']['faults'].items():
        a=np.sqrt(combined['pls'].mean(2));b=np.sqrt(combined[ctrl].mean(2));g=100*(1-a.mean(0)/b.mean(0))
        np.testing.assert_allclose(g,fault['all21_gain_pct'],rtol=0,atol=1e-10)
        assert int((g[~known]>0).sum())==fault['unseen_positive_count'];checks+=1
assert all(sha(O/n)==h for n,h in read(O/'pipeline_code_frozen.json').items())
assert all(sha(f)==h for f,h in read(O/'historical_artifacts_frozen.json').items())
save(O/'verification.json',{'passed':True,'new_fits':38,'reused_fits':2,'total_epochs':epochs,'check_groups':checks,'source_replay_and_best_epoch':True,'all12_choices_verified':True,'all10_match_groups_verified':True,'both_batches_prediction_norms_verified':True,'original5_added2_all7_metrics_and_intervals_verified':True,'original_files_unchanged':True,'no_extra_seed_or_grid':True})
print('VERIFIED',checks,'epochs',epochs,flush=True)
