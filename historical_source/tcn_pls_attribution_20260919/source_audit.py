# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
import sys
sys.dont_write_bytecode=True
import json,time
from pathlib import Path
O=Path(__file__).resolve().parent;W=O.parent
sys.path.insert(0,str(W/'experiment_backbone_fit_v1'))
from run import torch,np,read,sha,seed_model,infer,load_source,mse
P=W/'experiment_erm_pls_factor_v1';D=W/'experiment_erm_direction_v1';T=W/'final_erm_221_230_v1'
def save(n,obj): (O/n).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def log(*args):
    s=' '.join(map(str,args));print(s,flush=True)
    with (O/'progress.log').open('a',encoding='utf-8') as f:f.write(s+'\n')

def main():
    assert not (O/'protocol.json').exists(),'No automatic rerun'
    pls=read(P/'source_frozen.json');direction=read(D/'source_frozen.json')
    records={r['key']:{**r,'kind':'baseline' if r['strength']==0 else 'pls'} for r in pls['details']}
    for r in direction['details']:
        if r['strength']>0:records[r['key']]={**r,'kind':r['control']}
    assert len(records)==30
    files=[O/'协议.md',Path(__file__),P/'source_frozen.json',D/'source_frozen.json',T/'predictions.npz',T/'rows.npz',T/'acquisition.json',
        W/'experiment_robust_tcn_v1/normal_minmax.npz',W/'experiment_backbone_fit_v1/run.py',W/'experiment_backbone_fit_v1/backbones.py',
        Path('<LOCAL_PATH>')]
    files += [Path(r['folder'])/n for r in records.values() for n in ['mean.pt','source_predictions.npz','history.json']]
    hashes={str(p):sha(p) for p in files}
    for r in records.values():assert hashes[str(Path(r['folder'])/'mean.pt')]==r['checkpoint_sha256']
    save('protocol.json',{'zero_training':True,'unique_models':30,'evaluation_runs':list(range(221,231)),
         'cost_caliper_percentage_points':.1,'suppression_caliper_percentage_points':5.,'hashes':hashes})
    _,_,_,vx,vy,vg,_,_=load_source()
    assert len(vx)==9849
    with np.load(W/'experiment_directional_a_v1/basis.npz') as d:
        log('PLS basis keys',','.join(d.files))
    start=time.perf_counter();rows=[]
    for key,r in sorted(records.items()):
        m=seed_model('tcn7',r['seed']);m.load_state_dict(torch.load(Path(r['folder'])/'mean.pt',weights_only=True,map_location='cpu'))
        prediction=infer(m,vx)
        with np.load(Path(r['folder'])/'source_predictions.npz') as d:np.testing.assert_allclose(prediction,d['prediction'],rtol=0,atol=1e-7)
        assert abs(mse(prediction,vy)-r['source_mse'])<1e-10
        assert min(read(Path(r['folder'])/'history.json'),key=lambda h:h['val_mse'])['epoch']==r['best_epoch']
        energies=[]
        for i in range(0,len(vx),128):
            x=vx[i:i+128].clone().requires_grad_(True)
            g=torch.autograd.grad(m(x).sum(),x)[0]
            assert g[:,:-7].abs().max()==0
            energies.append(g[:,-7:].reshape(len(x),231).square().mean(1).detach().numpy())
        row={**r,'common_full_gradient_energy':float(np.concatenate(energies).astype(float).mean())};rows.append(row)
        save('source_records_partial.json',rows);log('SOURCE',len(rows),key,'seconds',round(time.perf_counter()-start))
    indexed={r['key']:r for r in rows};policies={};pairs=[]
    for seed in [45,46,47]:
        base=indexed[f's{seed}_erm_l0'];pc=next(c for c in pls['choices'] if c['seed']==seed)
        for r in [r for r in rows if r['seed']==seed]:
            r['source_cost_pct']=100*(np.sqrt(r['source_mse']/base['source_mse'])-1)
            r['full_gradient_suppression_pct']=100*(1-r['common_full_gradient_energy']/base['common_full_gradient_energy'])
            r['source_budget_eligible']=r['source_mse']<=pc['bound']+1e-15
        policies.setdefault('erm',{})[str(seed)]=base['key']
        policies.setdefault('pls_budget',{})[str(seed)]=pc['budget_key']
        policies.setdefault('pls_minimum',{})[str(seed)]=pc['minimum_key']
        for kind in ['pca','global']:
            dc=next(c for c in direction['choices'] if c['seed']==seed and c['kind']==kind)
            policies.setdefault(kind+'_budget',{})[str(seed)]=dc['key']
            policies.setdefault(kind+'_minimum',{})[str(seed)]=dc['minimum_key']
            anchor=indexed[pc['budget_key']]; candidates=[]
            for r in [r for r in rows if r['seed']==seed and r['kind']==kind]:
                c=r['source_cost_pct']-anchor['source_cost_pct'];h=r['full_gradient_suppression_pct']-anchor['full_gradient_suppression_pct']
                candidates.append({'key':r['key'],'cost_gap_pp':c,'suppression_gap_pp':h,'distance':(c/.1)**2+(h/5)**2,
                    'eligible':bool(r['source_budget_eligible'] and abs(c)<=.1 and abs(h)<=5)})
            ok=[c for c in candidates if c['eligible']]
            chosen=min(ok,key=lambda c:(c['distance'],indexed[c['key']]['strength']))['key'] if ok else None
            pairs.append({'seed':seed,'control':kind,'anchor':anchor['key'],'matched':chosen,'candidates':candidates})
    for name,mapping in policies.items():
        if name=='erm':continue
        kind,rule=name.rsplit('_',1)
        for seed in [45,46,47]:
            options=[r for r in rows if r['seed']==seed and r['kind'] in ['baseline',kind]]
            if rule=='minimum':expected=min(options,key=lambda r:(r['source_mse'],r['strength']))['key'];assert expected==mapping[str(seed)]
    assert all(sha(Path(p))==h for p,h in hashes.items())
    required=sorted({k for p in policies.values() for k in p.values()}|{p['matched'] for p in pairs if p['matched']})
    save('source_frozen.json',{'records':rows,'policies':policies,'matched_pairs':pairs,'required_target_keys':required,
        'new_target_predictions_accessed':False,'source_seconds':time.perf_counter()-start})
    log('FROZEN',json.dumps(policies),json.dumps([{k:p[k] for k in ['seed','control','matched']} for p in pairs]))

if __name__=='__main__':main()
