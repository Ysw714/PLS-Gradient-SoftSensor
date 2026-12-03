# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Independent source choices, original-unit predictions, group metrics and intervals."""
from run_extension import *

p=read(O/'protocol.json');s=read(O/'source_frozen.json');ev=read(O/'evaluation.json');summary=read(O/'summary.json')
assert sha(O/'protocol.json')==s['protocol_sha256'] and sha(O/'source_frozen.json')==ev['source_frozen_sha256']
assert all(sha(f)==h for f,h in p['hashes'].items())
assert all(sha(O/n)==h for n,h in read(O/'downstream_code_frozen.json').items())
checks=0;epochs=0;source_replays=0;max_source_difference=0.
for name,source in s['settings'].items():
    rows=source['records'];assert len(rows)==28
    assert {(r['seed'],r['kind'],r['strength']) for r in rows}=={(seed,k,l) for seed in NEW_SEEDS for k,l in p['schedule'][name][str(seed)]}
    with np.load(BASE/name/'source_data.npz') as z:vx=torch.tensor(z['val_x']);vy=z['val_y'];vg=z['val_group']
    with np.load(BASE/name/'transforms.npz') as z:bases={k:torch.tensor(z[k]) for k in ['pls','pca']}
    for r in rows:
        folder=Path(r['folder']);assert sha(folder/'mean.pt')==r['checkpoint_sha256']
        h=read(folder/'history.json');assert len(h)==r['epochs_run']<=30
        assert min(h,key=lambda v:v['val_mse'])['epoch']==r['best_epoch'];epochs+=len(h)
        with np.load(folder/'source_predictions.npz') as z:pred=z['prediction']
        err=pred.astype(float)-vy.astype(float)
        assert abs(np.linalg.norm(err)**2/len(err)-r['source_mse'])<1e-10
        runs=np.stack([(err[vg==j].reshape(7,469)**2).mean(1) for j in range(3)]).mean(0)
        np.testing.assert_allclose(runs,r['run_mse'],rtol=0,atol=1e-12)
        m=model(r['seed']);assert state_hash(m)==r['initial_hash']==p['initial_hashes'][str(r['seed'])]
        m.load_state_dict(torch.load(folder/'mean.pt',weights_only=True,map_location='cpu'))
        ids=np.array([0,468,3290,7035,9848]);error=float(np.max(np.abs(infer(m,vx[ids])-pred[ids])))
        assert error<2e-6;source_replays+=len(ids);max_source_difference=max(max_source_difference,error)
        assert (folder/'last_training_state.pt').exists();checks+=1
        # Independently verify stored full-validation energy using the quadratic projection identity.
        for kind in (['pls','pca'] if r['kind']=='erm' else [r['kind']]):
            q=bases[kind];parts=[]
            for i in range(0,len(vx),128):
                xx=vx[i:i+128].clone().requires_grad_(True)
                grad=torch.autograd.grad(m(xx).sum(),xx)[0]
                assert grad[:,:-7].abs().max()==0
                g=grad[:,-7:].reshape(len(xx),231).double();qq=q.double()
                parts.append(((g.square().sum(1)-(g@qq).square().sum(1))/223).detach().numpy())
            independent=float(np.concatenate(parts).mean())
            assert np.isclose(independent,r['energies'][kind],rtol=1e-4,atol=1e-9);checks+=1
    for c in source['choices']:
        opts=[r for r in rows if r['seed']==c['seed'] and r['kind'] in ['erm',c['kind']]]
        base=next(r for r in opts if r['kind']=='erm');bound=base['source_mse']+np.std(base['run_mse'],ddof=1)/np.sqrt(7)
        eligible=[r for r in opts if r['source_mse']<=bound+1e-15]
        best=min(eligible,key=lambda r:(r['energies'][c['kind']],r['source_mse'],r['strength']))
        assert best['key']==c['key'] and abs(bound-c['bound'])<1e-12
        assert min(opts,key=lambda r:(r['source_mse'],r['strength']))['key']==c['minimum_key'];checks+=1
assert epochs<=1680 and summary['new_epochs']==epochs
with np.load(O/'main/identity.npz') as z:identity={k:z[k] for k in z.files}
with np.load(O/'main/trajectory_mse.npz') as z:cubes={k:z[k] for k in z.files}
settings=summary['settings'];assert set(cubes)=={f'{setting}_{method}_{seed}' for setting in settings for method in ['erm','pls','pca'] for seed in ALL_SEEDS}
with np.load(W/'experiment_unseen33_v1/scalers.npz') as z:oxm,oxs,oys=z['x_mean'],z['x_scale'],float(z['y_scale'][0])
with np.load(W/'final_erm_221_230_v1/rows.npz') as z:old_x=z['x']
target_replays=0;max_target_difference=0.
for key,policy in ev['policies'].items():
    with np.load(O/'main'/f'{key}_prediction.npz') as z:pred=z['prediction']
    err=(pred-identity['y']).reshape(21,10,929)
    np.testing.assert_allclose(np.linalg.norm(err,axis=2)**2/929,cubes[key],atol=1e-12,rtol=1e-10);checks+=1
    m=model(policy['seed']);m.load_state_dict(torch.load(Path(policy['folder'])/'mean.pt',weights_only=True,map_location='cpu'))
    with np.load(BASE/policy['setting']/'transforms.npz') as z:tr={k:z[k] for k in z.files}
    for track in [0,73,209]:
        points=[0,464,928];windows=[]
        for j in points:
            physical=old_x[track,j:j+32].astype(float)*oxs+oxm
            standardized=((physical-tr['x_mean'])/tr['x_scale']).astype('float32')
            windows.append((standardized-tr['x_low'])/tr['x_span'])
        out=infer(m,torch.tensor(np.stack(windows)))
        yy=(out.astype(float)*float(tr['y_span'])+float(tr['y_low']))*float(tr['y_scale'][0])+float(tr['y_mean'][0])
        difference=float(np.max(np.abs(yy-pred[track*929+np.array(points)])))
        assert difference<2e-5;max_target_difference=max(max_target_difference,difference);target_replays+=len(points)
draws=np.random.default_rng(20260919).integers(0,10,(2000,10));common=np.isin(np.arange(21),p['primary_target_faults'])
for group,g in summary['groups'].items():
    ids=g['seeds']
    for setting,fs in settings.items():
        boot={};masks={'common16':common,'own_known':np.isin(np.arange(21),fs),'own_unseen':~np.isin(np.arange(21),fs),'normal':np.arange(21)==0}
        for method in ['erm','pls','pca']:
            cube=np.stack([cubes[f'{setting}_{method}_{seed}'] for seed in ids]);boot[method]={}
            for label,mask in masks.items():
                values=np.array([(float(c[mask].sum())/(mask.sum()*10))**.5 for c in cube]);r=g['metrics'][setting][method][label]
                np.testing.assert_allclose(values,r['per_seed'],rtol=0,atol=1e-12)
                assert abs(values.mean()-r['mean'])<1e-12 and abs(values.std(ddof=1)-r['sd'])<1e-12
                if label in ['common16','own_known']:
                    boot[method][label]=np.array([np.sqrt(cube[:,mask][:,:,draw].mean((1,2))).mean() for draw in draws])
                checks+=1
        for ctrl in ['erm','pca']:
            r=g['comparisons'][setting][ctrl]
            ci=np.quantile(100*(1-boot['pls']['common16']/boot[ctrl]['common16']),[.025,.975])
            cc=np.quantile(100*(boot['pls']['own_known']/boot[ctrl]['own_known']-1),[.025,.975])
            np.testing.assert_allclose(ci,r['common16_gain_ci95'],rtol=0,atol=1e-9)
            np.testing.assert_allclose(cc,r['known_cost_ci95'],rtol=0,atol=1e-9);checks+=1
old=read(BASE/'results.json')
for setting in settings:
    for method in ['erm','pls','pca']:
        for label,value in old['means'][setting][method].items():assert abs(summary['groups']['original3']['means'][setting][method][label]-value)<1e-12
with np.load(W/'review_validation_20260928/external_comparison_v1/main/comparison_cubes.npz') as z:
    for method in ['erm','pls','pca']:
        for i,seed in enumerate(ALL_SEEDS):np.testing.assert_allclose(cubes[f'S0_{method}_{seed}'],z[method][i]*oys**2,rtol=0,atol=1e-12)
assert all(sha(f)==h for f,h in p['hashes'].items())
save(O/'verification.json',{'passed':True,'check_groups':checks,'new_fits':56,'new_epochs':epochs,
    'source_prediction_spot_replays':source_replays,'max_source_replay_difference':max_source_difference,
    'target_prediction_spot_replays':target_replays,'max_target_replay_difference':max_target_difference,
    'source_energy_projection_identity_verified':True,'all16_source_choices_verified':True,
    'original3_added4_all7_metrics_and_intervals_verified':True,'S0_original_unit_conversion_verified':True,
    'original_files_unchanged':True,'no_extra_seeds_or_grid':True})
print('VERIFIED',checks,'new_epochs',epochs,flush=True)
