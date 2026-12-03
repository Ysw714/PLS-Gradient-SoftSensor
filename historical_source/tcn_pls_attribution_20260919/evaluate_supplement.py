# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
import sys
sys.dont_write_bytecode=True
from source_audit import O,W,P,D,T,torch,np,read,sha,seed_model,infer,save,log,Path
import time,json

def main():
    assert not (O/'results.json').exists(),'No automatic rerun'
    s=read(O/'source_frozen.json');p=read(O/'protocol.json');frozen_hash=sha(O/'source_frozen.json')
    assert all(sha(Path(a))==h for a,h in p['hashes'].items())
    records={r['key']:r for r in s['records']};acquisition=read(T/'acquisition.json')
    cached_by_hash={r['sha256']:f"s{r['seed']}_{r['method']}" for r in acquisition['models']}
    pack={};origin={};start=time.perf_counter()
    with np.load(T/'predictions.npz') as old:
        for k in ['y','fault','run','sample']:pack[k]=old[k]
        for key in s['required_target_keys']:
            h=records[key]['checkpoint_sha256']
            if h in cached_by_hash:pack[key]=old[cached_by_hash[h]];origin[key]='cached'
    missing=[k for k in s['required_target_keys'] if k not in pack]
    assert len(missing)<=18
    assert set(np.unique(pack['run']))==set(range(221,231))
    with np.load(T/'rows.npz') as d:
        raw=d['x']
        for k in ['y','fault','run','sample']:np.testing.assert_array_equal(pack[k],d[k][:,31:].ravel())
    with np.load(W/'experiment_robust_tcn_v1/normal_minmax.npz') as d:lo,span,yl,ys=d['x_low'],d['x_range'],float(d['y_low']),float(d['y_range'])
    for key in missing:
        row=records[key];m=seed_model('tcn7',row['seed'])
        m.load_state_dict(torch.load(Path(row['folder'])/'mean.pt',weights_only=True,map_location='cpu'));parts=[]
        for a in raw:
            a=(a-lo)/span
            window=np.lib.stride_tricks.sliding_window_view(a,32,axis=0).transpose(0,2,1).copy()
            parts.append(infer(m,torch.tensor(window))*ys+yl)
        pack[key]=np.concatenate(parts);origin[key]='new_inference';log('SCORED',key,'seconds',round(time.perf_counter()-start))
    np.savez_compressed(O/'predictions.npz',**pack)
    known=np.isin(np.arange(21),[0,1,10]);cube={};metrics={}
    assert np.array_equal(pack['fault'].reshape(21,10,929)[:,0,0],np.arange(21))
    assert np.array_equal(pack['run'].reshape(21,10,929)[0,:,0],np.arange(221,231))
    for key in s['required_target_keys']:
        error=pack[key].astype(float)-pack['y'].astype(float)
        cube[key]=(error.reshape(21,10,929)**2).mean(2)
        metrics[key]={subset:float(np.sqrt(cube[key][mask].mean())) for subset,mask in [('known',known),('unseen',~known)]}
    np.savez_compressed(O/'trajectory_mse.npz',**cube)
    policies={};boot={};draws=np.random.default_rng(20260919).integers(0,10,(2000,10))
    for name,mapping in s['policies'].items():
        keys=[mapping[str(seed)] for seed in [45,46,47]]
        c=np.stack([cube[k] for k in keys])
        policies[name]={'keys':keys,'per_seed':[metrics[k] for k in keys],
            'mean':{g:float(np.mean([metrics[k][g] for k in keys])) for g in ['known','unseen']}}
        boot[name]={}
        for g,mask in [('known',known),('unseen',~known)]:
            perrun=c[:,mask,:].mean(1)
            boot[name][g]=np.sqrt(perrun[:,draws].mean(2)).mean(0)
    contrasts={}
    for a,b in [(k+'_budget',k+'_minimum') for k in ['pls','pca','global']]+[(k+'_budget','erm') for k in ['pls','pca','global']]+[('pls_budget','pca_budget'),('pls_budget','global_budget')]:
        gain=100*(1-boot[a]['unseen']/boot[b]['unseen']);cost=100*(boot[a]['known']/boot[b]['known']-1)
        contrasts[a+'_vs_'+b]={'unseen_gain_pct':100*(1-policies[a]['mean']['unseen']/policies[b]['mean']['unseen']),
            'known_cost_pct':100*(policies[a]['mean']['known']/policies[b]['mean']['known']-1),
            'unseen_gain_ci95':np.quantile(gain,[.025,.975]).tolist(),'known_cost_ci95':np.quantile(cost,[.025,.975]).tolist(),
            'per_seed_unseen_gain_pct':[100*(1-x['unseen']/y['unseen']) for x,y in zip(policies[a]['per_seed'],policies[b]['per_seed'])]}
    pairs=[]
    for pair in s['matched_pairs']:
        if pair['matched'] is None:pairs.append({**pair,'target_comparison':None});continue
        a,b=metrics[pair['anchor']],metrics[pair['matched']]
        pairs.append({**pair,'target_comparison':{'anchor':a,'control':b,'unseen_gain_pct':100*(1-a['unseen']/b['unseen']),
            'known_cost_pct':100*(a['known']/b['known']-1)}})
    assert frozen_hash==sha(O/'source_frozen.json')
    assert all(sha(Path(a))==h for a,h in p['hashes'].items())
    save('results.json',{'complete':True,'policies':policies,'contrasts':contrasts,'matched_pairs':pairs,'metrics':metrics,
        'origins':origin,'new_training':0,'new_checkpoint_inferences':len(missing),'reused_predictions':len(origin)-len(missing),
        'new_runs':0,'source_frozen_sha256':frozen_hash,'original_files_unchanged':True,'seconds':time.perf_counter()-start,
        'identity':'post-hoc attribution on already exposed221-230, not a new blind test',
        'bootstrap_scope':'2000 paired Run blocks, fixed models/seeds/fault types; descriptive unadjusted intervals'})
    log('COMPLETE',json.dumps({k:v['mean'] for k,v in policies.items()}))

if __name__=='__main__':main()
