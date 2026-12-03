# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
from common import *

def main():
    result=read(O/'results.json');protocol=read(O/'protocol.json')
    assert result['complete'] and result['new_fits']==42
    checks=0;maximum=0.;replays=0
    for name in SETS:
        folder=O/name;s=read(folder/'source_frozen.json');prepared=read(folder/'prepared.json')
        assert len(s['records'])==21
        assert {(r['seed'],r['kind'],r['strength']) for r in s['records']}=={tuple(x) for x in protocol['orders'][name]}
        assert sha(folder/'source_data.npz')==prepared['source_data_sha256'] and sha(folder/'transforms.npz')==prepared['transforms_sha256']
        with np.load(folder/'source_data.npz') as d:
            y=d['val_y'];bg=d['val_group'];vx=torch.tensor(d['val_x'])
            for row in s['records']:
                dest=folder/row['key'];assert sha(dest/'mean.pt')==row['checkpoint_sha256']
                history=read(dest/'history.json');best=min(history,key=lambda h:h['val_mse'])
                assert best['epoch']==row['best_epoch'] and len(history)==row['epochs_run']<=30
                with np.load(dest/'source_predictions.npz') as z:pred=z['prediction']
                error=np.subtract(pred,y,dtype=float)
                observed=float(np.linalg.norm(error)**2/len(error));assert abs(observed-row['source_mse'])<1e-10
                rm=np.stack([(error[bg==j].reshape(7,469)**2).mean(1) for j in range(3)]).mean(0)
                np.testing.assert_allclose(rm,row['run_mse'],rtol=0,atol=1e-12)
                m=model(row['seed']);assert state_hash(m)==row['initial_hash']
                m.load_state_dict(torch.load(dest/'mean.pt',weights_only=True,map_location='cpu'))
                ids=np.array([0,468,3290,7035,9848]);replay=infer(m,vx[ids]);difference=float(np.max(np.abs(replay-pred[ids])))
                maximum=max(maximum,difference);assert difference<2e-6;replays+=len(ids)
                assert (dest/'last_training_state.pt').exists();checks+=1
        for choice in s['choices']:
            rows=[r for r in s['records'] if r['seed']==choice['seed'] and r['kind'] in ['erm',choice['kind']]]
            base=next(r for r in rows if r['kind']=='erm');bound=base['source_mse']+np.std(base['run_mse'],ddof=1)/np.sqrt(7)
            eligible=[r for r in rows if r['source_mse']<=bound+1e-15]
            winner=min(eligible,key=lambda r:(r['energies'][choice['kind']],r['source_mse'],r['strength']))
            assert winner['key']==choice['key'] and abs(bound-choice['bound'])<1e-12
            assert min(rows,key=lambda r:(r['source_mse'],r['strength']))['key']==choice['minimum_key']
    target_checks=0
    with np.load(O/'predictions.npz') as d,np.load(O/'trajectory_mse.npz') as cells:
        assert set(np.unique(d['run']))==set(range(221,231))
        with np.load(W/'final_erm_221_230_v1/rows.npz') as old:old_x=old['x']
        with np.load(W/'experiment_unseen33_v1/scalers.npz') as old:oxm,oxs=old['x_mean'],old['x_scale']
        target_replays=0;target_max_difference=0.
        for row in result['rows']:
            key=row['key'];e=d[key]-d['y'];fs=row['source_faults']
            for group,mask in [('common16',np.isin(d['fault'],protocol['primary_target_faults'])),('own_known',np.isin(d['fault'],fs)),
                               ('own_unseen',~np.isin(d['fault'],fs)),('normal',d['fault']==0)]:
                value=float(np.linalg.norm(e[mask])/np.sqrt(mask.sum()));assert abs(value-row[group])<1e-10;target_checks+=1
            np.testing.assert_allclose((e.reshape(21,10,929)**2).mean(2),cells[key],rtol=0,atol=1e-12)
            if row['setting']!='S0':
                folder=O/row['setting'];m=model(row['seed'])
                m.load_state_dict(torch.load(folder/row['selected_key']/'mean.pt',weights_only=True,map_location='cpu'))
                with np.load(folder/'transforms.npz') as tr:
                    for track in [0,73,209]:
                        points=np.array([0,128,464,928]);windows=[]
                        for j in points:
                            physical=old_x[track,j:j+32].astype(float)*oxs+oxm
                            standardized=((physical-tr['x_mean'])/tr['x_scale']).astype('float32')
                            windows.append((standardized-tr['x_low'])/tr['x_span'])
                        pred=infer(m,torch.tensor(np.stack(windows)))
                        physical_y=(pred.astype(float)*float(tr['y_span'])+float(tr['y_low']))*float(tr['y_scale'][0])+float(tr['y_mean'][0])
                        error=float(np.max(np.abs(physical_y-d[key][track*929+points])))
                        target_max_difference=max(target_max_difference,error);target_replays+=len(points);assert error<2e-5
        # Check all bootstrap intervals independently, looping over paired Run draws.
        draws=np.random.default_rng(20260919).integers(0,10,(2000,10))
        for name,fs in result['settings'].items():
            boot={}
            for method in ['erm','pls','pca']:
                rr=[r for r in result['rows'] if r['setting']==name and r['method']==method]
                for group in ['common16','own_known','own_unseen','normal']:
                    assert abs(np.mean([r[group] for r in rr])-result['means'][name][method][group])<1e-12
                cube=np.stack([cells[f'{name}_{method}_{seed}'] for seed in [45,46,47]])
                boot[method]={}
                for group,mask in [('common16',np.isin(np.arange(21),protocol['primary_target_faults'])),('own_known',np.isin(np.arange(21),fs))]:
                    boot[method][group]=np.array([np.mean([np.sqrt(cube[j,mask][:,ix].mean()) for j in range(3)]) for ix in draws])
            for control in ['erm','pca']:
                c=result['comparisons'][name][control]
                gain=100*(1-boot['pls']['common16']/boot[control]['common16'])
                cost=100*(boot['pls']['own_known']/boot[control]['own_known']-1)
                np.testing.assert_allclose(np.percentile(gain,[2.5,97.5]),c['common16_gain_ci95'],atol=1e-9,rtol=0)
                np.testing.assert_allclose(np.percentile(cost,[2.5,97.5]),c['known_cost_ci95'],atol=1e-9,rtol=0)
    with np.load(W/'experiment_unseen33_v1/scalers.npz') as n:ys=float(n['y_scale'][0])
    old=read(W/'final_erm_221_230_v1/results.json')['means']
    for method,key in [('erm','baseline'),('pls','pls10'),('pca','pca10')]:
        for a,b in [('own_known','known'),('own_unseen','unseen')]:
            assert abs(result['means']['S0'][method][a]-old[key][b]*ys)<1e-10
    assert all(sha(path)==h for path,h in protocol['hashes'].items())
    for path,meta in read(O/'extraction_protocol.json')['files'].items():assert sha(path)==meta['sha256']
    assert all(sha(O/name/'source_frozen.json')==h for name,h in result['source_frozen_hashes'].items())
    save(O/'verification.json',{'passed':True,'source_models_checked':checks,'fixed_source_window_replays':replays,'max_replay_difference':maximum,
        'target_metrics_independently_checked':target_checks,'all_bootstrap_intervals_recomputed':True,'source_choices_verified':True,
        'fixed_target_window_replays':target_replays,'max_target_replay_difference':target_max_difference,
        'S0_original_units_reconciled':True,'original_raw_and_model_hashes_unchanged':True})
    print('VERIFIED',checks,target_checks,maximum)

if __name__=='__main__':main()
