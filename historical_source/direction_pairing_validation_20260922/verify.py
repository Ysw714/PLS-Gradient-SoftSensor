# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Independent arithmetic and artifact audit; no retraining."""
from pathlib import Path
import hashlib,json
import numpy as np
O=Path(__file__).resolve().parent;W=O.parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def close(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
p=read(O/'protocol.json');s=read(O/'source_frozen.json');records={r['key']:r for r in s['records']}
assert len(records)==p['new_fit_cap']==27
assert all(sha(f)==h for f,h in p['hashes'].items())
assert all(sha(O/f)==h for f,h in read(O/'evaluation_implementation_frozen.json')['files'].items())
with np.load('<LOCAL_PATH>') as d:y=d['Y_val'].astype('float32').ravel()
with np.load(W/'experiment_robust_tcn_v1/normal_minmax.npz') as n:y=(y-float(n['y_low']))/float(n['y_range'])
epochs=0
for r in records.values():
    folder=Path(r['folder']);assert sha(folder/'mean.pt')==r['checkpoint_sha256']
    history=read(folder/'history.json');epochs+=len(history)
    assert len(history)<=30 and r['best_epoch']==min(history,key=lambda z:z['val_mse'])['epoch']
    with np.load(folder/'source_predictions.npz') as d:
        err=d['prediction'].astype(float)-y.astype(float)
    close(float(np.linalg.norm(err)**2/len(err)),r['source_mse'])
    b=s['baselines'][str(r['seed'])]
    close(100*((r['source_mse']/b['source_mse'])**.5-1),r['source_cost_pct'])
    close(100*(1-r['full']/b['full']),r['full_gradient_suppression_pct'])
assert epochs<=810
for c in s['choices']:
    candidates=[r for r in records.values() if (r['seed'],r['qid'])==(c['seed'],c['qid'])]
    b=s['baselines'][str(c['seed'])];base={**b,'sensitivity':b['sensitivities'][str(c['qid'])]}
    close(c['bound'],b['source_mse']+np.std(b['run_mse'],ddof=1)/7**.5)
    chosen=min([r for r in [base]+candidates if r['source_mse']<=c['bound']+1e-15],key=lambda r:(r['sensitivity'],r['source_mse'],r['strength']))
    assert chosen['key']==c['budget_key']
for pair in s['matched_pairs']:
    valid=[r for r in pair['candidates'] if records[r['key']]['eligible'] and abs(r['cost_gap_pp'])<=.1 and abs(r['suppression_gap_pp'])<=5]
    chosen=min(valid,key=lambda r:((r['cost_gap_pp']/.1)**2+(r['suppression_gap_pp']/5)**2,r['strength']))['key'] if valid else None
    assert chosen==pair['matched']
counts={};known=np.isin(np.arange(21),[0,1,10]);draws=np.random.default_rng(20260922).integers(0,10,(2000,10))
for batch in ['main','later']:
    d=O/batch;res=read(d/'results.json');assert res['source_frozen_sha256']==sha(O/'source_frozen.json')
    root=W/('final_erm_221_230_v1' if batch=='main' else 'mamba_direction_transfer_20260918/completion_package/heldout231_240')
    with np.load(d/'identity.npz') as z:truth=z['y'].astype(float)
    with np.load(d/'trajectory_mse.npz') as z:cubes={k:z[k] for k in z.files}
    for file in d.glob('*_prediction.npz'):
        key=file.stem.removesuffix('_prediction')
        with np.load(file) as z:err=(z['prediction'].astype(float)-truth).reshape(21,10,929)
        # Norm aggregation independent of evaluation's squared-error mean expression.
        close(np.linalg.norm(err,axis=2)**2/929,cubes[key])
    policies={}
    with np.load(root/'trajectory_mse.npz') as z:
        if batch=='main':
            for label,key in [('erm','baseline'),('pls','pls10'),('pca','pca10'),('global','global1')]:policies[label]=z[key]
        else:
            for label in ['erm','pls']:policies[label]=np.stack([z[f'tcn_{label}_s{seed}'] for seed in [45,46,47]])
    for qid in p['Q_ids']:
        selected=sorted([c for c in s['choices'] if c['qid']==qid],key=lambda c:c['seed'])
        for rule,field in [('budget','budget_key'),('fixed10','fixed10_key')]:policies[f'q{qid}_{rule}']=np.stack([cubes[c[field]] for c in selected])
    boot={}
    for name,cube in policies.items():
        boot[name]={}
        for group,mask in [('known',known),('unseen',~known)]:
            v=np.sqrt(np.mean(cube[:,mask,:],axis=(1,2)));close(v,res['per_seed'][name][group]);close(v.mean(),res['means'][name][group])
            # Explicit per-resample aggregation, retaining paired Run IDs.
            boot[name][group]=np.array([np.sqrt(cube[:,mask,:][:,:,row].mean((1,2))).mean() for row in draws])
    for name in policies:
        if name=='pls':continue
        c=res['contrasts']['pls_vs_'+name]
        close(100*(1-res['means']['pls']['unseen']/res['means'][name]['unseen']),c['unseen_gain_pct'])
        close(np.quantile(100*(1-boot['pls']['unseen']/boot[name]['unseen']),[.025,.975]),c['unseen_gain_ci95'])
        close(np.quantile(100*(boot['pls']['known']/boot[name]['known']-1),[.025,.975]),c['known_cost_ci95'])
    counts[batch]={'prediction_files':len(list(d.glob('*_prediction.npz'))),'policies':len(policies),'comparisons':len(res['contrasts']),'bootstrap_repetitions_verified':2000}
report={'passed':True,'new_fits':27,'total_epochs':epochs,'source_choices_verified':9,'match_groups_verified':9,'batches':counts,'all_original_hashes_unchanged':True,'implementation_frozen_hashes_unchanged':True,'checks':'saved-source MSE, best epoch, checkpoint hashes, budget selection, caliper matching, target prediction norm aggregation, policy means, all conditional intervals'}
(O/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report),flush=True)
