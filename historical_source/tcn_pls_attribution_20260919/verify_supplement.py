# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
import sys
sys.dont_write_bytecode=True
from source_audit import O,W,P,D,T,torch,np,read,sha,seed_model,infer,load_source,save,Path

def main():
    r=read(O/'results.json');s=read(O/'source_frozen.json');p=read(O/'protocol.json')
    assert r['complete'] and r['new_training']==0 and r['new_runs']==0
    assert sha(O/'source_frozen.json')==r['source_frozen_sha256']
    assert all(sha(Path(path))==h for path,h in p['hashes'].items())
    records={a['key']:a for a in s['records']};check_count=0
    with np.load(O/'predictions.npz') as data,np.load(O/'trajectory_mse.npz') as cells:
        known=np.isin(data['fault'],[0,1,10]);derived={}
        for key in s['required_target_keys']:
            err=np.subtract(data[key],data['y'],dtype=float)
            for g,mask in [('known',known),('unseen',~known)]:
                score=float(np.linalg.norm(err[mask])/np.sqrt(mask.sum()))
                assert abs(score-r['metrics'][key][g])<1e-10;check_count+=1
            np.testing.assert_allclose((err.reshape(21,10,929)**2).mean(2),cells[key],rtol=0,atol=1e-12)
        for name,policy in r['policies'].items():
            for g in ['known','unseen']:
                value=np.mean([r['metrics'][key][g] for key in policy['keys']])
                assert abs(value-policy['mean'][g])<1e-12
        # Reproduce new predictions only on fixed windows, not another whole evaluation.
        with np.load(T/'rows.npz') as source:raw=source['x']
        with np.load(W/'experiment_robust_tcn_v1/normal_minmax.npz') as n:lo,span,yl,ys=n['x_low'],n['x_range'],float(n['y_low']),float(n['y_range'])
        maximum=0.;replays=0
        for key,origin in r['origins'].items():
            if origin!='new_inference':continue
            row=records[key];model=seed_model('tcn7',row['seed']);model.load_state_dict(torch.load(Path(row['folder'])/'mean.pt',weights_only=True,map_location='cpu'))
            for track in [0,73,209]:
                a=(raw[track]-lo)/span
                indices=np.array([0,128,464,928]);window=np.stack([a[i:i+32] for i in indices])
                prediction=infer(model,torch.tensor(window))*ys+yl
                error=float(np.max(np.abs(prediction-data[key][track*929+indices])))
                maximum=max(maximum,error);assert error<2e-5;replays+=len(indices)
        # Independent loop-based paired Run bootstrap.
        draws=np.random.default_rng(20260919).integers(0,10,(2000,10));bg=np.isin(np.arange(21),[0,1,10])
        boots={name:{'known':[],'unseen':[]} for name in r['policies']}
        for name,policy in r['policies'].items():
            cube=np.stack([cells[key] for key in policy['keys']])
            for indices in draws:
                for g,mask in [('known',bg),('unseen',~bg)]:
                    boots[name][g].append(float(np.mean([np.sqrt(cube[j,mask][:,indices].mean()) for j in range(3)])))
        for name,contrast in r['contrasts'].items():
            a,b=name.split('_vs_')
            gain=100*(1-np.asarray(boots[a]['unseen'])/boots[b]['unseen'])
            cost=100*(np.asarray(boots[a]['known'])/boots[b]['known']-1)
            np.testing.assert_allclose(np.percentile(gain,[2.5,97.5]),contrast['unseen_gain_ci95'],atol=1e-10,rtol=0)
            np.testing.assert_allclose(np.percentile(cost,[2.5,97.5]),contrast['known_cost_ci95'],atol=1e-10,rtol=0)
    for pair in s['matched_pairs']:
        anchor=records[pair['anchor']];ok=[]
        for cand in pair['candidates']:
            item=records[cand['key']]
            c=item['source_cost_pct']-anchor['source_cost_pct'];h=item['full_gradient_suppression_pct']-anchor['full_gradient_suppression_pct']
            valid=item['source_budget_eligible'] and abs(c)<=.1 and abs(h)<=5
            assert valid==cand['eligible']
            assert abs((c/.1)**2+(h/5)**2-cand['distance'])<1e-9
            if valid:ok.append(cand)
        expected=min(ok,key=lambda a:(a['distance'],records[a['key']]['strength']))['key'] if ok else None
        assert expected==pair['matched']
    old=read(T/'results.json')['means']
    for a,b in [('erm','baseline'),('pls_budget','pls10'),('pca_budget','pca10'),('global_budget','global1')]:
        for g in ['known','unseen']:assert abs(r['policies'][a]['mean'][g]-old[b][g])<1e-12
    # Re-derive original budget selections using their own regularizers, including ERM.
    raw_pls=read(P/'source_frozen.json');raw_dir=read(D/'source_frozen.json')
    for seed in [45,46,47]:
        pp=[a for a in raw_pls['details'] if a['seed']==seed];base=next(a for a in pp if a['strength']==0)
        bound=base['source_mse']+np.std(base['run_mse'],ddof=1)/np.sqrt(7)
        assert min([a for a in pp if a['source_mse']<=bound+1e-15],key=lambda a:(a['sensitivity'],a['source_mse'],a['strength']))['key']==s['policies']['pls_budget'][str(seed)]
        for kind in ['pca','global']:
            rr=[a for a in raw_dir['details'] if a['seed']==seed and a['control']==kind]
            assert min([a for a in rr if a['source_mse']<=bound+1e-15],key=lambda a:(a['energy'],a['source_mse'],a['strength']))['key']==s['policies'][kind+'_budget'][str(seed)]
    assert all(sha(Path(path))==h for path,h in p['hashes'].items())
    save('verification.json',{'passed':True,'independent_metric_checks':check_count,'new_prediction_fixed_window_replays':replays,
        'maximum_replay_difference':maximum,'all_2000_bootstrap_draws_recomputed':True,'matching_and_budget_rules_verified':True,
        'original_final_means_reproduced':True,'old_files_unchanged':True,'new_training':0})
    print('VERIFIED',check_count,replays,maximum)

if __name__=='__main__':main()
