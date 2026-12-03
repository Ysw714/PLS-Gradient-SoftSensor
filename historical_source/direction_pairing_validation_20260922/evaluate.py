# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Score the frozen candidate union on both predeclared exposed Run batches."""
from train import *

def main(batch):
    assert batch in ['main','later']
    out=O/batch;out.mkdir(exist_ok=True);assert not (out/'results.json').exists()
    s=read(O/'source_frozen.json');p=read(O/'protocol.json');frozen_hash=sha(O/'source_frozen.json')
    assert s['complete'] and not s['target_accessed']
    assert all(sha(f)==h for f,h in p['hashes'].items())
    root=W/('final_erm_221_230_v1' if batch=='main' else 'mamba_direction_transfer_20260918/completion_package/heldout231_240')
    start_run=221 if batch=='main' else 231
    with np.load(root/'rows.npz') as z:
        raw=z['x'];identity={k:z[k][:,31:].ravel() for k in ['y','fault','run','sample']}
    assert raw.shape==(210,960,33)
    assert np.array_equal(identity['fault'].reshape(21,10,929)[:,0,0],np.arange(21))
    assert np.array_equal(identity['run'].reshape(21,10,929)[0,:,0],np.arange(start_run,start_run+10))
    assert np.array_equal(identity['sample'].reshape(210,929),np.tile(np.arange(32,961),(210,1)))
    old={};cube={};pack=dict(identity)
    with np.load(root/'predictions.npz') as z:
        for k in identity:np.testing.assert_array_equal(identity[k],z[k])
    with np.load(root/'trajectory_mse.npz') as z:
        if batch=='main':
            for label,key in [('erm','baseline'),('pls','pls10'),('pca','pca10'),('global','global1')]:old[label]=z[key].copy()
        else:
            for label in ['erm','pls']:old[label]=np.stack([z[f'tcn_{label}_s{seed}'] for seed in [45,46,47]])
    for j,seed in enumerate([45,46,47]):cube[f's{seed}_erm_l0']=old['erm'][j]
    with np.load(W/'experiment_robust_tcn_v1/normal_minmax.npz') as z:lo,span,yl,ys=z['x_low'],z['x_range'],float(z['y_low']),float(z['y_range'])
    # Check target coordinate and window identity against saved baseline predictions.
    replays=[]
    with np.load(root/'predictions.npz') as cached:
        for seed in [45,46,47]:
            model=seed_model('tcn7',seed)
            model.load_state_dict(torch.load(W/f'experiment_erm_pls_factor_v1/erm_{seed}_lambda0/mean.pt',weights_only=True,map_location='cpu'))
            old_key=f's{seed}_baseline' if batch=='main' else f'tcn_erm_s{seed}'
            for trajectory in [0,60,170]:
                x=np.lib.stride_tricks.sliding_window_view((raw[trajectory]-lo)/span,32,axis=0).transpose(0,2,1).copy()
                replay=infer(model,torch.tensor(x))*ys+yl
                delta=float(np.max(np.abs(replay-cached[old_key][trajectory*929:(trajectory+1)*929])))
                assert delta<4e-6,(old_key,trajectory,delta)
                replays.append({'seed':seed,'trajectory':trajectory,'max_difference':delta})
    save(out/'baseline_replay.json',replays)
    records={r['key']:r for r in s['records']};origins={};start=time.time()
    for key in s['required_target_keys']:
        if key in cube:origins[key]='cached_ERM';continue
        r=records[key];assert sha(Path(r['folder'])/'mean.pt')==r['checkpoint_sha256']
        m=seed_model('tcn7',r['seed']);m.load_state_dict(torch.load(Path(r['folder'])/'mean.pt',weights_only=True,map_location='cpu'))
        parts=[]
        for a in raw:
            w=np.lib.stride_tricks.sliding_window_view((a-lo)/span,32,axis=0).transpose(0,2,1).copy()
            parts.append(infer(m,torch.tensor(w))*ys+yl)
        pred=np.concatenate(parts);assert pred.shape==identity['y'].shape and np.isfinite(pred).all()
        np.savez_compressed(out/f'{key}_prediction.npz',prediction=pred)
        err=pred.astype(float)-identity['y'].astype(float)
        cube[key]=(err.reshape(21,10,929)**2).mean(2);origins[key]='new_inference'
        np.savez_compressed(out/'trajectory_mse_partial.npz',**cube)
        print('SCORED',batch,key,round(time.time()-start,1),flush=True)
    np.savez_compressed(out/'trajectory_mse.npz',**cube)
    np.savez_compressed(out/'identity.npz',**identity)
    policies=dict(old)
    for qid in QS:
        choices=sorted([c for c in s['choices'] if c['qid']==qid],key=lambda c:c['seed'])
        for rule,field in [('budget','budget_key'),('fixed10','fixed10_key')]:policies[f'q{qid}_{rule}']=np.stack([cube[c[field]] for c in choices])
    known=np.isin(np.arange(21),[0,1,10]);means={};perseed={};boots={}
    draws=np.random.default_rng(20260922).integers(0,10,(2000,10))
    for name,c in policies.items():
        perseed[name]={};means[name]={};boots[name]={}
        for group,mask in [('known',known),('unseen',~known)]:
            perseed[name][group]=np.sqrt(c[:,mask,:].mean((1,2))).tolist()
            means[name][group]=float(np.mean(perseed[name][group]))
            boots[name][group]=np.sqrt(c[:,mask,:].mean(1)[:,draws].mean(2)).mean(0)
    contrasts={}
    for name in policies:
        if name=='pls':continue
        gain=100*(1-boots['pls']['unseen']/boots[name]['unseen']);cost=100*(boots['pls']['known']/boots[name]['known']-1)
        contrasts['pls_vs_'+name]={'unseen_gain_pct':100*(1-means['pls']['unseen']/means[name]['unseen']),'known_cost_pct':100*(means['pls']['known']/means[name]['known']-1),'per_seed_unseen_gain_pct':(100*(1-np.array(perseed['pls']['unseen'])/np.array(perseed[name]['unseen']))).tolist(),'unseen_gain_ci95':np.quantile(gain,[.025,.975]).tolist(),'known_cost_ci95':np.quantile(cost,[.025,.975]).tolist()}
    paired=[]
    for pair in s['matched_pairs']:
        if pair['matched'] is None:paired.append({**pair,'target_comparison':None});continue
        j=[45,46,47].index(pair['seed']);ctrl=cube[pair['matched']];anchor=old['pls'][j]
        paired.append({**pair,'target_comparison':{'unseen_gain_pct':float(100*(1-np.sqrt(anchor[~known].mean()/ctrl[~known].mean()))),'known_cost_pct':float(100*(np.sqrt(anchor[known].mean()/ctrl[known].mean())-1))}})
    matrix=np.array([perseed[f'q{qid}_budget']['unseen'] for qid in QS])
    real=np.array(perseed['pls']['unseen']);seed_average_gains=100*(1-real/matrix.mean(0))
    rule={'per_seed_gain_vs_Q_mean':seed_average_gains.tolist(),'all_seed_means_favor_real':bool(np.all(seed_average_gains>0)),'positive_Q_comparisons':sum(contrasts[f'pls_vs_q{q}_budget']['unseen_gain_pct']>0 for q in QS)}
    assert sha(O/'source_frozen.json')==frozen_hash
    assert all(sha(f)==h for f,h in p['hashes'].items())
    save(out/'results.json',{'complete':True,'batch':batch,'runs':list(range(start_run,start_run+10)),'means':means,'per_seed':perseed,'contrasts':contrasts,'matched_pairs':paired,'descriptive_consistency_rule':rule,'origins':origins,'source_frozen_sha256':frozen_hash,'new_training':0,'new_runs':0,'evaluation_seconds':time.time()-start,'identity':'retrospective supplementary evaluation; both batches previously exposed','interval_scope':'2000 paired Run resamples, fixed Q/seeds/models/faults; no training-level p-values','all_original_hashes_unchanged':True})
    print('BATCH_COMPLETE',batch,json.dumps(rule),flush=True)
if __name__=='__main__':main(sys.argv[1])
