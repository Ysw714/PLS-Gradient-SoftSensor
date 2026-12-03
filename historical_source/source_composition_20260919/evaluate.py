# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
from common import *

def main():
    assert not (O/'results.json').exists(),'No automatic rerun'
    p=read(O/'protocol.json');frozen={name:read(O/name/'source_frozen.json') for name in SETS}
    assert all(v['complete'] and v['new_fits']==21 for v in frozen.values())
    source_hash={name:sha(O/name/'source_frozen.json') for name in SETS};start=time.perf_counter()
    with np.load(W/'experiment_unseen33_v1/scalers.npz') as d:oxm,oxs,oym,oys=d['x_mean'],d['x_scale'],float(d['y_mean'][0]),float(d['y_scale'][0])
    with np.load(W/'final_erm_221_230_v1/rows.npz') as d:
        raw=d['x'].astype(float)*oxs+oxm
        pack={k:d[k][:,31:].ravel() for k in ['fault','run','sample']}
        pack['y']=d['y'][:,31:].astype(float).ravel()*oys+oym
    assert set(np.unique(pack['run']))==set(range(221,231))
    np.testing.assert_array_equal(pack['fault'].reshape(21,10,929)[:,0,0],np.arange(21))
    np.testing.assert_array_equal(pack['run'].reshape(21,10,929)[0,:,0],np.arange(221,231))
    policies={};origins={}
    with np.load(W/'final_erm_221_230_v1/predictions.npz') as old:
        for k in ['fault','run','sample']:np.testing.assert_array_equal(old[k],pack[k])
        np.testing.assert_array_equal(old['y'].astype(float)*oys+oym,pack['y'])
        for seed in [45,46,47]:
            for method,oldname in [('erm','baseline'),('pls','pls10'),('pca','pca10')]:
                key=f'S0_{method}_{seed}';pack[key]=old[f's{seed}_{oldname}'].astype(float)*oys+oym
                policies[key]={'setting':'S0','seed':seed,'method':method,'source_faults':[0,1,10]};origins[key]='cached'
    for name,fs in SETS.items():
        folder=O/name;s=frozen[name];records={r['key']:r for r in s['records']}
        with np.load(folder/'transforms.npz') as n:tr={k:n[k] for k in n.files}
        unique={}
        for seed in [45,46,47]:
            base=next(r for r in s['records'] if r['seed']==seed and r['kind']=='erm')
            for method in ['erm','pls','pca']:
                chosen=base['key'] if method=='erm' else next(c['key'] for c in s['choices'] if c['seed']==seed and c['kind']==method)
                row=records[chosen];key=f'{name}_{method}_{seed}'
                if chosen not in unique:
                    m=model(seed);assert sha(folder/chosen/'mean.pt')==row['checkpoint_sha256']
                    m.load_state_dict(torch.load(folder/chosen/'mean.pt',weights_only=True,map_location='cpu'));parts=[]
                    for a in raw:
                        std=((a-tr['x_mean'])/tr['x_scale']).astype('float32')
                        win=np.lib.stride_tricks.sliding_window_view(std,32,axis=0).transpose(0,2,1).copy()
                        pred=infer(m,torch.tensor((win-tr['x_low'])/tr['x_span']))
                        parts.append((pred.astype(float)*float(tr['y_span'])+float(tr['y_low']))*float(tr['y_scale'][0])+float(tr['y_mean'][0]))
                    unique[chosen]=np.concatenate(parts);log(O,'SCORED',name,chosen,'seconds',round(time.perf_counter()-start))
                pack[key]=unique[chosen];policies[key]={'setting':name,'seed':seed,'method':method,'source_faults':fs,'selected_key':chosen,'strength':row['strength']}
                origins[key]='new_inference'
    np.savez_compressed(O/'predictions.npz',**pack)
    cubes={};rows=[]
    for key,policy in policies.items():
        error=pack[key]-pack['y'];cube=(error.reshape(21,10,929)**2).mean(2);cubes[key]=cube
        masks={'common16':np.isin(np.arange(21),p['primary_target_faults']),'own_known':np.isin(np.arange(21),policy['source_faults']),
               'own_unseen':~np.isin(np.arange(21),policy['source_faults']),'normal':np.arange(21)==0}
        rows.append({**policy,'key':key,**{g:float(np.sqrt(cube[mask].mean())) for g,mask in masks.items()}})
    np.savez_compressed(O/'trajectory_mse.npz',**cubes)
    means={};comparisons={};bootstrap={};draws=np.random.default_rng(20260919).integers(0,10,(2000,10))
    for name,fs in {'S0':[0,1,10],**SETS}.items():
        means[name]={};bootstrap[name]={}
        for method in ['erm','pls','pca']:
            rr=[r for r in rows if r['setting']==name and r['method']==method]
            means[name][method]={g:float(np.mean([r[g] for r in rr])) for g in ['common16','own_known','own_unseen','normal']}
            cube=np.stack([cubes[f'{name}_{method}_{seed}'] for seed in [45,46,47]])
            bootstrap[name][method]={}
            for g,mask in [('common16',np.isin(np.arange(21),p['primary_target_faults'])),('own_known',np.isin(np.arange(21),fs))]:
                perrun=cube[:,mask,:].mean(1);bootstrap[name][method][g]=np.sqrt(perrun[:,draws].mean(2)).mean(0)
        comparisons[name]={}
        for control in ['erm','pca']:
            a,b=means[name]['pls'],means[name][control]
            bgain=100*(1-bootstrap[name]['pls']['common16']/bootstrap[name][control]['common16'])
            bcost=100*(bootstrap[name]['pls']['own_known']/bootstrap[name][control]['own_known']-1)
            gains=[100*(1-next(r['common16'] for r in rows if r['key']==f'{name}_pls_{seed}')/next(r['common16'] for r in rows if r['key']==f'{name}_{control}_{seed}')) for seed in [45,46,47]]
            comparisons[name][control]={'common16_gain_pct':100*(1-a['common16']/b['common16']),'own_known_cost_pct':100*(a['own_known']/b['own_known']-1),
                'common16_gain_ci95':np.quantile(bgain,[.025,.975]).tolist(),'known_cost_ci95':np.quantile(bcost,[.025,.975]).tolist(),
                'per_seed_gain_pct':gains,'positive_seed_count':sum(g>0 for g in gains)}
    assert all(sha(O/name/'source_frozen.json')==h for name,h in source_hash.items())
    assert all(sha(path)==h for path,h in p['hashes'].items())
    save(O/'results.json',{'complete':True,'new_fits':42,'settings':{'S0':[0,1,10],**SETS},'means':means,'comparisons':comparisons,'rows':rows,
        'source_frozen_hashes':source_hash,'old_files_unchanged':True,'new_test_runs':0,'test_identity':'exposed221-230; sensitivity supplement',
        'units':'recorded XMEAS35 mole percentage points, inverse stored scalers; not instantaneous physical truth',
        'bootstrap':'2000 paired Run draws conditional on fixed seeds, fault set and model choices; unadjusted descriptive intervals','evaluation_seconds':time.perf_counter()-start})
    log(O,'COMPLETE',comparisons)

if __name__=='__main__':main()
