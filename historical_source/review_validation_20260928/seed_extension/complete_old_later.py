# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Fill only the missing six historical source-selected control predictions."""
from train_extension import *
assert (O/'source_frozen.json').exists()
assert not (O/'old_later_controls.npz').exists()
original=read(W/'tcn_pls_attribution_20260919/source_frozen.json');records={r['key']:r for r in original['records']}
selection={f'{kind}_{seed}':records[original['policies'][kind+'_budget'][str(seed)]] for kind in ['pca','global'] for seed in [45,46,47]}
save(O/'old_later_scoring_protocol.json',{'selection':selection,'purpose':'same-batch five-seed reporting, no retraining, historical source choices unchanged','runs':list(range(231,241))})
root=W/'mamba_direction_transfer_20260918/completion_package/heldout231_240'
with np.load(root/'rows.npz') as z:raw=z['x'];truth=z['y'][:,31:].ravel()
with np.load(W/'experiment_robust_tcn_v1/normal_minmax.npz') as z:lo,span,yl,ys=z['x_low'],z['x_range'],float(z['y_low']),float(z['y_range'])
pack={};cubes={}
for key,r in selection.items():
    assert sha(Path(r['folder'])/'mean.pt')==r['checkpoint_sha256']
    m=seed_model('tcn7',r['seed']);m.load_state_dict(torch.load(Path(r['folder'])/'mean.pt',weights_only=True,map_location='cpu'));parts=[]
    for a in raw:
        w=np.lib.stride_tricks.sliding_window_view((a-lo)/span,32,axis=0).transpose(0,2,1).copy();parts.append(infer(m,torch.tensor(w))*ys+yl)
    pred=np.concatenate(parts);e=pred.astype(float)-truth.astype(float);pack[key]=pred;cubes[key]=(e.reshape(21,10,929)**2).mean(2)
    print('OLD_LATER_COMPLETE',key,flush=True)
np.savez_compressed(O/'old_later_predictions.npz',y=truth,**pack)
np.savez_compressed(O/'old_later_controls.npz',**cubes)
