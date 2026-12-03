# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Both predeclared exposed batches, no selection using target scores."""
from train_extension import *
def main(batch):
    assert batch in ['main','later'];out=O/batch;out.mkdir(exist_ok=True);assert not (out/'results.json').exists()
    p=read(O/'protocol.json');s=read(O/'source_frozen.json');sh=sha(O/'source_frozen.json');records={r['key']:r for r in s['records']}
    root=W/('final_erm_221_230_v1' if batch=='main' else 'mamba_direction_transfer_20260918/completion_package/heldout231_240')
    with np.load(root/'rows.npz') as z:raw=z['x'];identity={k:z[k][:,31:].ravel() for k in ['y','fault','run','sample']}
    assert np.array_equal(identity['fault'].reshape(21,10,929)[:,0,0],np.arange(21))
    assert set(np.unique(identity['run']))==set(range(221 if batch=='main' else 231,231 if batch=='main' else 241))
    with np.load(W/'experiment_robust_tcn_v1/normal_minmax.npz') as z:lo,span,yl,ys=z['x_low'],z['x_range'],float(z['y_low']),float(z['y_range'])
    # Replay a historical ERM trajectory to validate target coordinates in each batch.
    old=seed_model('tcn7',45);old.load_state_dict(torch.load(W/'experiment_erm_pls_factor_v1/erm_45_lambda0/mean.pt',weights_only=True,map_location='cpu'))
    win=np.lib.stride_tricks.sliding_window_view((raw[0]-lo)/span,32,axis=0).transpose(0,2,1).copy();pred=infer(old,torch.tensor(win))*ys+yl
    with np.load(root/'predictions.npz') as z:np.testing.assert_allclose(pred,z['s45_baseline' if batch=='main' else 'tcn_erm_s45'][:929],rtol=0,atol=4e-6)
    cubes={};start=time.time()
    for key in s['required_target_keys']:
        r=records[key];assert sha(Path(r['folder'])/'mean.pt')==r['checkpoint_sha256'];m=seed_model('tcn7',r['seed']);m.load_state_dict(torch.load(Path(r['folder'])/'mean.pt',weights_only=True,map_location='cpu'));parts=[]
        for a in raw:
            w=np.lib.stride_tricks.sliding_window_view((a-lo)/span,32,axis=0).transpose(0,2,1).copy();parts.append(infer(m,torch.tensor(w))*ys+yl)
        prediction=np.concatenate(parts);np.savez_compressed(out/f'{key}_prediction.npz',prediction=prediction)
        e=prediction.astype(float)-identity['y'].astype(float);assert np.isfinite(e).all();cubes[key]=(e.reshape(21,10,929)**2).mean(2)
        np.savez_compressed(out/'partial_cubes.npz',**cubes);print('SCORE',batch,key,round(time.time()-start,1),flush=True)
    np.savez_compressed(out/'trajectory_mse.npz',**cubes);np.savez_compressed(out/'identity.npz',**identity)
    known=np.isin(np.arange(21),[0,1,10]);metrics={k:{g:float(np.sqrt(c[m].mean())) for g,m in [('known',known),('unseen',~known)]} for k,c in cubes.items()}
    policies={}
    for kind,keys in s['policies'].items():
        rr=[metrics[keys[str(seed)]] for seed in [48,49]];policies[kind]={'keys':keys,'per_seed':rr,'mean':{g:float(np.mean([r[g] for r in rr])) for g in ['known','unseen']}}
    pairs=[]
    for pair in s['pairs']:
        comp=None
        if pair['matched']:
            a,b=metrics[pair['anchor']],metrics[pair['matched']];comp={'gain_pct':100*(1-a['unseen']/b['unseen']),'known_cost_pct':100*(a['known']/b['known']-1)}
        pairs.append({**pair,'target_comparison':comp})
    assert sha(O/'source_frozen.json')==sh and all(sha(f)==h for f,h in p['hashes'].items())
    save(out/'results.json',{'complete':True,'batch':batch,'metrics':metrics,'policies':policies,'pairs':pairs,'source_frozen_sha256':sh,'old_files_unchanged':True,'new_training_during_evaluation':0,'scope':'added seeds48/49, exposed targets, source-only choice frozen before scoring'})
if __name__=='__main__':main(sys.argv[1])
