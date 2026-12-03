# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
from common_pca import *
import pandas as pd
assert not (OUT/'evaluation.json').exists()
records=[]
for seed in [45,46,47]:records+=json.loads((OUT/f'training_seed{seed}.json').read_text(encoding='utf-8'))['records']
old=json.loads((PRIOR/'source_selection.json').read_text(encoding='utf-8'))
norm=np.load(ROB/'normal_minmax.npz');q=torch.tensor(np.load(OUT/'basis.npz')['pca'])
with np.load(DATA) as d:vx=torch.tensor((d['X_val'].astype('float32')-norm['x_low'])/norm['x_range']);vg=d['M_val'].astype(int)
runs=np.tile(np.repeat(np.arange(26,33),469),3);details=[];sourcepack={}
with np.load(PRIOR/'source_predictions.npz') as src:
 vy=src['y'];sourcepack['y']=vy
 for seed in [45,46,47]:
  b=next(r for r in old['details'] if r['seed']==seed and r['kind']=='baseline')
  cand=[dict(seed=seed,kind='baseline',strength=0.,folder=b['folder'],mean_score=b['mse'],hashes={'mean':b['hash']})]+[r for r in records if r['seed']==seed]
  bb=np.array(b['run_mse']);bound=float(bb.mean()+bb.std(ddof=1)/np.sqrt(7));each=[]
  for r in cand:
   f=Path(r['folder'])/'mean.pt';assert sha(f)==r['hashes']['mean']
   m=TCN_Baseline(input_dim=33,hidden_dim=64);m.load_state_dict(torch.load(f,map_location='cpu',weights_only=True));m.eval()
   pred=base.infer(m,vx);mse=base.mse(pred,vy);assert abs(mse-r['mean_score'])<1e-10
   energy=[]
   for i in range(0,len(vx),128):
    x=vx[i:i+128].clone().requires_grad_(True);g=torch.autograd.grad(m(x).sum(),x)[0][:,-7:,:].reshape(len(x),231);g=g-(g@q)@q.T
    energy.append(g.square().sum(1).detach().numpy()/223)
   key=f"s{seed}_{r['kind']}_l{r['strength']:g}_mean";sourcepack[key]=pred;sourcepack[key+'_energy']=np.concatenate(energy)
   each.append(dict(**r,key=key,mse=mse,sensitivity=float(sourcepack[key+'_energy'].astype(float).mean()),bound=bound))
  eligible=[r for r in each if r['mse']<=bound+1e-15];chosen=min(eligible,key=lambda r:(r['sensitivity'],r['mse'],r['strength']))
  details.append(dict(seed=seed,candidates=each,selected=chosen))
np.savez_compressed(OUT/'source_predictions.npz',**sourcepack);save('selection.json',dict(details=details,target_not_read=True))
print('SOURCE SELECTION FROZEN',[(d['seed'],d['selected']['strength']) for d in details],flush=True)
# Only now look up old target references and score new selected PCA checkpoints.
with np.load(PRIOR/'confirmation_rows.npz') as d:tx=d['x']
with np.load(PRIOR/'predictions.npz') as d:
 pack={k:d[k] for k in ['y','fault','run','sample']}
 for seed in [45,46,47]:
  for kind in ['baseline','global','random','quality']:
   k=f's{seed}_baseline_l0_mean' if kind=='baseline' else next(r['key'] for r in old['selected'] if r['seed']==seed and r['rule']=='budget' and r['method']==kind)
   pack[k]=d[k]
rows=[]
for dd in details:
 r=dd['selected'];m=TCN_Baseline(input_dim=33,hidden_dim=64);m.load_state_dict(torch.load(Path(r['folder'])/'mean.pt',map_location='cpu',weights_only=True))
 chunks=[]
 for a in tx:
  w=np.lib.stride_tricks.sliding_window_view(((a-norm['x_low'])/norm['x_range']),32,axis=0).transpose(0,2,1).copy()
  chunks.append(base.infer(m,torch.tensor(w))*float(norm['y_range'])+float(norm['y_low']))
 pack[r['key']]=np.concatenate(chunks)
 keys={'pca':r['key']}
 for kind in ['baseline','global','random','quality']:
  keys[kind]=f"s{r['seed']}_baseline_l0_mean" if kind=='baseline' else next(z['key'] for z in old['selected'] if z['seed']==r['seed'] and z['rule']=='budget' and z['method']==kind)
 for method,key in keys.items():
  for subset in ['known','unseen']:
   mask=np.isin(pack['fault'],[0,1,10]);mask=mask if subset=='known' else ~mask
   rows.append(dict(seed=r['seed'],method=method,key=key,subset=subset,rmse=base.mse(pack[key][mask],pack['y'][mask])**.5))
np.savez_compressed(OUT/'predictions.npz',**pack);pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
save('evaluation.json',dict(rows=rows,selected=[d['selected'] for d in details],new_fits=9,reuse='Existing pipeline-confirm baselines and all reference methods',developmental=True))
print(pd.DataFrame(rows).query("subset=='unseen'").pivot(index='seed',columns='method',values='rmse').to_string())
