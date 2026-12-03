# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Development-only source selector audit; no training and no target-result reads."""
import sys,json
from pathlib import Path
sys.dont_write_bytecode=True
OUT=Path(__file__).resolve().parent;PREV=OUT.parent/'experiment_directional_strength_v1'
sys.path.insert(0,str(PREV))
from common_strength import np,torch,TCN_Baseline,DATA,sha,ROB,OLD,base
def save(n,o):(OUT/n).write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
assert not (OUT/'protocol.json').exists(),'Do not repeat source selection'
t=json.loads((PREV/'training_complete.json').read_text(encoding='utf-8'))
files=[PREV/'source_predictions.npz',PREV/'training_complete.json',DATA,OLD/'basis.npz',ROB/'normal_minmax.npz']
files += [Path(r['folder'])/'mean.pt' for r in t['records']]
save('protocol.json',dict(question='Can a source-only error-budget selector recover useful selective sensitivity constraints without target tuning?',
    status='Retrospective developmental selector audit. Target outcomes informed the proposed hypothesis in prior turns; this is NOT independent validation.',
    candidates='Exactly 20 existing mean-source-MSE checkpoints, 2 seeds, baseline and global/random/quality at lambda .1,1,10; no new training/epochs/grid.',
    primary='For each seed use common baseline pooled source MSE + 1*SEM of its 7 Run-level pooled MSEs. Within each method including baseline select smallest own penalized gradient energy per dimension, tie by source MSE then smaller lambda.',
    sem='Unweighted mean of three equal-sized source backgrounds per Run; sample sd(ddof1)/sqrt(7). Heuristic error allowance, not engineering tolerance, equivalence test, or proof of no harm.',
    sensitivity='Global full gradient/231; random and quality own complement gradient/223. Baseline scored separately under each objective, all source validation rows, same normalized units.',
    diagnostics='Tolerance multipliers0,.5,1,2 fixed before source analysis; main1 only. Delete-one-Run selection recomputes source loss/baseline SEM AND sensitivity on remaining6. Checkpoints already selected using all7 Runs; this is stability analysis, NOT held-out performance.',
    comparison='Baseline, historical minimum-source-MSE selector, and this rule applied fairly to all3 methods. Frozen selection before target metrics read. No target-based tolerance modification.',
    hashes={str(f):sha(f) for f in files}))
norm=np.load(ROB/'normal_minmax.npz')
with np.load(DATA) as d:
    vx=torch.tensor((d['X_val'].astype('float32')-norm['x_low'])/norm['x_range'])
    vg=d['M_val'].astype(int)
runs=np.tile(np.repeat(np.arange(26,33),469),3)
assert len(vx)==9849 and np.array_equal(vg,np.repeat([0,1,2],7*469))
b=np.load(OLD/'basis.npz');qs={kind:torch.tensor(b[kind]) for kind in ['quality','random']}
for q in qs.values():assert torch.allclose(q.T@q,torch.eye(8),atol=1e-6)
details=[];arrays=dict(run=runs,group=vg)
with np.load(PREV/'source_predictions.npz') as d:
    y=d['y'];assert np.array_equal(d['group'],vg)
    for r in t['records']:
        k=f"s{r['seed']}_{r['kind']}_l{r['strength']:g}_mean"
        pred=d[k];loss=(pred.astype(float)-y.astype(float))**2
        f=Path(r['folder'])/'mean.pt';assert sha(f)==r['hashes']['mean']
        m=TCN_Baseline(input_dim=33,hidden_dim=64);m.load_state_dict(torch.load(f,map_location='cpu',weights_only=True));m.eval()
        np.testing.assert_allclose(base.infer(m,vx),pred,rtol=0,atol=1e-8)
        energies=[]
        for i in range(0,len(vx),128):
            x=vx[i:i+128].clone().requires_grad_(True)
            g=torch.autograd.grad(m(x).sum(),x)[0][:,-7:,:].reshape(len(x),231)
            cols=[g.square().sum(1)/231]
            for kind in ['random','quality']:
                q=qs[kind];res=g-(g@q)@q.T;cols.append(res.square().sum(1)/223)
            energies.append(torch.stack(cols,1).detach().numpy())
        energy=np.concatenate(energies).astype(float)
        rl=[float(loss[runs==run].mean()) for run in range(26,33)]
        re={kind:[float(energy[runs==run,j].mean()) for run in range(26,33)] for j,kind in enumerate(['global','random','quality'])}
        details.append(dict(key=k,seed=r['seed'],kind=r['kind'],strength=r['strength'],mse=float(loss.mean()),run_mse=rl,run_sensitivity=re))
        arrays[k+'_loss']=loss;arrays[k+'_energy']=energy
        print('SOURCE CHECKED',k,flush=True)
np.savez_compressed(OUT/'source_diagnostics.npz',**arrays)
def select(seed,method,mult,omit=None):
    keep=[i for i in range(7) if i!=omit]
    baseline=next(r for r in details if r['seed']==seed and r['kind']=='baseline')
    errors=np.array(baseline['run_mse'])[keep];mean=float(errors.mean());sem=float(errors.std(ddof=1)/np.sqrt(len(keep)));bound=mean+mult*sem
    cand=[r for r in details if r['seed']==seed and r['kind'] in ['baseline',method]]
    eligible=[r for r in cand if np.mean(np.array(r['run_mse'])[keep])<=bound+1e-15]
    selected=min(eligible,key=lambda r:(np.mean(np.array(r['run_sensitivity'][method])[keep]),np.mean(np.array(r['run_mse'])[keep]),r['strength']))
    return dict(seed=seed,method=method,multiplier=mult,omitted_run=None if omit is None else omit+26,baseline_mse=mean,sem=sem,bound=bound,key=selected['key'],kind=selected['kind'],strength=selected['strength'],source_mse=float(np.mean(np.array(selected['run_mse'])[keep])),sensitivity=float(np.mean(np.array(selected['run_sensitivity'][method])[keep])),eligible=[r['key'] for r in eligible])
selections=[select(s,k,m) for s in [43,44] for k in ['global','random','quality'] for m in [0,.5,1,2]]
stability=[select(s,k,1,i) for s in [43,44] for k in ['global','random','quality'] for i in range(7)]
assert all(sha(Path(f))==h for f,h in json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))['hashes'].items())
save('source_selection.json',dict(details=details,selections=selections,stability=stability,zero_new_training=True,target_results_not_read_by_this_script=True))
print('SOURCE SELECTION FROZEN')
for s in selections:
    if s['multiplier']==1:print(s['seed'],s['method'],s['strength'],'baseline/SEM/bound',s['baseline_mse'],s['sem'],s['bound'])
