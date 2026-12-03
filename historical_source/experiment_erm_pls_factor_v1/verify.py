# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Independent verification from saved predictions only."""
from train import OUT,WORK,np,read,sha,save
p=read(OUT/'protocol.json');s=read(OUT/'source_frozen.json');r=read(OUT/'results.json')
assert all(sha(f)==h for f,h in p['hashes'].items())
assert sha(OUT/'evaluate.py')==s['evaluator_sha256']
assert len(list(OUT.glob('erm_*/result.json')))==12
for c in s['choices']:
    each=[a for a in s['details'] if a['seed']==c['seed']]
    base=next(a for a in each if a['strength']==0)
    bound=base['source_mse']+np.std(base['run_mse'],ddof=1)/np.sqrt(7)
    assert abs(bound-c['bound'])<1e-12
    best=min([a for a in each if a['source_mse']<=bound+1e-15],key=lambda a:(a['sensitivity'],a['source_mse'],a['strength']))
    assert best['key']==c['budget_key']
with np.load(OUT/'predictions.npz') as d, np.load(OUT/'trajectory_mse.npz') as t:
    assert set(np.unique(d['run']))==set(range(201,211))
    for row in r['rows']:
        seed,method=row['seed'],row['method']
        key=(next(a['budget_key'] for a in s['choices'] if a['seed']==seed) if method=='erm_pls_budget' else
             f's{seed}_erm_l10' if method=='erm_pls_fixed10' else f's{seed}_erm_l0' if method=='erm' else f's{seed}_{method}')
        e=d[key].astype(float)-d['y'].astype(float)
        for sub in ['known','unseen']:
            mask=np.isin(d['fault'],[0,1,10]);mask=mask if sub=='known' else ~mask
            assert abs(np.linalg.norm(e[mask])/np.sqrt(mask.sum())-row[sub])<1e-12
        np.testing.assert_allclose((e.reshape(21,10,929)**2).mean(2),t[method][seed-45],rtol=0,atol=1e-12)
    for sub in ['known','unseen']:
        mask=np.isin(np.arange(21),[0,1,10]);mask=mask if sub=='known' else ~mask
        vals=[]
        for i in range(3):
            vals.append(float(t['gdro_pls'][i,mask].mean()-t['gdro'][i,mask].mean()-t['erm_pls_fixed10'][i,mask].mean()+t['erm'][i,mask].mean()))
        np.testing.assert_allclose(vals,r['fixed10_MSE_interaction'][sub]['per_seed'],rtol=0,atol=1e-12)
paired=[]
for seed in [45,46,47]:
    full=next(a for a in r['rows'] if a['seed']==seed and a['method']=='gdro_pls')
    for method in ['erm','erm_pls_budget','gdro']:
        other=next(a for a in r['rows'] if a['seed']==seed and a['method']==method)
        paired.append({'seed':seed,'control':method,'full_unseen_gain_pct':100*(1-full['unseen']/other['unseen']),
                       'full_known_cost_pct':100*(full['known']/other['known']-1)})
save(OUT/'verification.json',{'passed':True,'new_fits':12,'metric_checks':30,'selection_checks':3,
     'interaction_checked':True,'paired_comparisons':paired,'original_hashes_unchanged':True,
     'no_new_inference':True,'results_sha256':sha(OUT/'results.json')})
print('VERIFIED',paired)
