# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Score only frozen S1/S2 new policies, reuse S0 and old3 in original units."""
from run_extension import *

def main():
    p=check();s=read(O/'source_frozen.json');assert s['complete'] and s['new_fits']==56
    assert not (O/'evaluation.json').exists()
    source_sha=sha(O/'source_frozen.json')
    out=O/'main';out.mkdir(exist_ok=True)
    with np.load(W/'experiment_unseen33_v1/scalers.npz') as z:
        oxm,oxs,oym,oys=z['x_mean'],z['x_scale'],float(z['y_mean'][0]),float(z['y_scale'][0])
    with np.load(W/'final_erm_221_230_v1/rows.npz') as z:
        raw=z['x'].astype(float)*oxs+oxm
        identity={k:z[k][:,31:].ravel() for k in ['fault','run','sample']}
        identity['y']=z['y'][:,31:].astype(float).ravel()*oys+oym
    assert set(np.unique(identity['run']))==set(range(221,231))
    assert identity['y'].shape==(195090,)
    np.testing.assert_array_equal(identity['fault'].reshape(21,10,929)[:,0,0],np.arange(21))
    np.testing.assert_array_equal(identity['run'].reshape(21,10,929)[0,:,0],np.arange(221,231))
    with np.load(BASE/'trajectory_mse.npz') as z:cubes={k:z[k] for k in z.files}
    with np.load(BASE/'predictions.npz') as z:
        for k in identity:np.testing.assert_allclose(z[k],identity[k],rtol=0,atol=1e-12)
    old_s0=read(W/'review_validation_20260928/external_comparison_v1/summary.json')
    assert old_s0['seed_order']==ALL_SEEDS
    with np.load(W/'review_validation_20260928/external_comparison_v1/main/comparison_cubes.npz') as z:
        for method in ['erm','pls','pca']:
            for i,seed in enumerate(ALL_SEEDS):
                key=f'S0_{method}_{seed}';c=z[method][i]*(oys**2)
                if key in cubes:np.testing.assert_allclose(c,cubes[key],rtol=0,atol=1e-12)
                cubes[key]=c
    policies={};unique_scored=0;started=time.time()
    for name,fs in SETS.items():
        frozen=s['settings'][name];records={r['key']:r for r in frozen['records']};cache={}
        with np.load(BASE/name/'transforms.npz') as z:tr={k:z[k] for k in z.files}
        for seed in NEW_SEEDS:
            base=next(r for r in frozen['records'] if r['seed']==seed and r['kind']=='erm')
            for method in ['erm','pls','pca']:
                chosen=base['key'] if method=='erm' else next(c['key'] for c in frozen['choices'] if c['seed']==seed and c['kind']==method)
                row=records[chosen];key=f'{name}_{method}_{seed}'
                if chosen not in cache:
                    m=model(seed);assert sha(Path(row['folder'])/'mean.pt')==row['checkpoint_sha256']
                    m.load_state_dict(torch.load(Path(row['folder'])/'mean.pt',weights_only=True,map_location='cpu'));parts=[]
                    for a in raw:
                        std=((a-tr['x_mean'])/tr['x_scale']).astype('float32')
                        win=np.lib.stride_tricks.sliding_window_view(std,32,axis=0).transpose(0,2,1).copy()
                        pred=infer(m,torch.tensor((win-tr['x_low'])/tr['x_span']))
                        parts.append((pred.astype(float)*float(tr['y_span'])+float(tr['y_low']))*float(tr['y_scale'][0])+float(tr['y_mean'][0]))
                    cache[chosen]=np.concatenate(parts);unique_scored+=1
                    print('SCORED',name,chosen,round(time.time()-started,1),flush=True)
                pred=cache[chosen];assert np.isfinite(pred).all()
                np.savez_compressed(out/f'{key}_prediction.npz',prediction=pred)
                err=(pred-identity['y']).reshape(21,10,929);cube=(err**2).mean(2)
                np.testing.assert_allclose(cube,np.linalg.norm(err,axis=2)**2/929,rtol=1e-10,atol=1e-12)
                cubes[key]=cube
                policies[key]={'setting':name,'seed':seed,'method':method,'selected_key':chosen,'folder':row['folder'],'strength':row['strength']}
                np.savez_compressed(out/'partial_cubes.npz',**cubes)
    assert len(cubes)==63
    np.savez_compressed(out/'trajectory_mse.npz',**cubes)
    np.savez_compressed(out/'identity.npz',**identity)
    assert sha(O/'source_frozen.json')==source_sha
    assert all(sha(f)==h for f,h in p['hashes'].items())
    save(O/'evaluation.json',{'complete':True,'policies':policies,'unique_new_models_scored':unique_scored,
        'new_policy_predictions':24,'all_policy_cells':63,'source_frozen_sha256':source_sha,
        'S0_scale_factor':oys,'all_original3_S0_cubes_reconciled':True,'new_training_during_evaluation':0})
    print('EVALUATION_COMPLETE63',flush=True)

if __name__=='__main__':main()
