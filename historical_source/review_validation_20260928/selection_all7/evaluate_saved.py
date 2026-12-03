# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Complete already-frozen source-minimum choices; no training or selection change."""
from pathlib import Path
import sys,json,hashlib
sys.dont_write_bytecode=True
O=Path(__file__).resolve().parent;W=O.parents[1]
sys.path.insert(0,str(W/'experiment_backbone_fit_v1'))
from run import torch,np,read,sha,seed_model,infer,mse,load_source

def save(name,obj):(O/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
assert not (O/'summary.json').exists()
seeds=list(range(43,50));known=np.isin(np.arange(21),[0,1,10])
olds=read(W/'tcn_pls_attribution_20260919/source_frozen.json')
ext={s:read(W/'review_validation_20260928'/folder/'source_frozen.json') for folder,ss in [('seed_extension',[48,49]),('seed_extension_43_44',[43,44])] for s in ss}
with np.load(W/'review_validation_20260928/external_comparison_v1/main/comparison_cubes.npz') as z:budget={k:z[k] for k in ['erm','pls','pca','global']}
with np.load(W/'tcn_pls_attribution_20260919/trajectory_mse.npz') as z:oldcubes={k:z[k] for k in z.files}
choices=[];missing={};cached={}
for seed in seeds:
 for kind in ['pls','pca','global']:
  if seed in [45,46,47]:
   key=olds['policies'][kind+'_minimum'][str(seed)];cached[key]=oldcubes[key]
   record=next(r for r in olds['records'] if r['key']==key)
  else:
   s=ext[seed];key=next(c['minimum_key'] for c in s['choices'] if c['seed']==seed and c['kind']==kind)
   record=next(r for r in s['records'] if r['key']==key)
   if key==s['policies']['erm'][str(seed)]:cached[key]=budget['erm'][seeds.index(seed)]
   elif key==s['policies'][kind][str(seed)]:cached[key]=budget[kind][seeds.index(seed)]
   else:missing[key]=record
  choices.append({'seed':seed,'kind':kind,'minimum_key':key,'minimum_lambda':record['strength']})
assert len(missing)==8
sourcefiles=[W/'tcn_pls_attribution_20260919/source_frozen.json',W/'review_validation_20260928/seed_extension/source_frozen.json',W/'review_validation_20260928/seed_extension_43_44/source_frozen.json',W/'review_validation_20260928/external_comparison_v1/main/comparison_cubes.npz']
hashes={str(p):sha(p) for p in sourcefiles}
save('protocol.json',{'choices':choices,'missing_keys':list(missing),'source_choices_unchanged':True,'new_fits':0,'new_target_inferences':8,'target':'exposed221-230 only','source_hashes':hashes,'script_sha256':sha(Path(__file__)),'reason':'Complete all7 source-rule comparison, retain original3; requested manuscript consistency, not target-based seed inclusion'})
_,_,_,vx,vy,_,_,_=load_source()
with np.load(W/'final_erm_221_230_v1/rows.npz') as z:raw=z['x'];truth=z['y'][:,31:].ravel().astype(float)
with np.load(W/'experiment_robust_tcn_v1/normal_minmax.npz') as z:lo,span,yl,ys=z['x_low'],z['x_range'],float(z['y_low']),float(z['y_range'])
checks=[]
for key,r in missing.items():
 folder=Path(r['folder']);assert sha(folder/'mean.pt')==r['checkpoint_sha256']
 model=seed_model('tcn7',r['seed']);model.load_state_dict(torch.load(folder/'mean.pt',weights_only=True,map_location='cpu'))
 assert abs(mse(infer(model,vx),vy)-r['source_mse'])<1e-12
 parts=[]
 for a in raw:
  x=np.lib.stride_tricks.sliding_window_view((a-lo)/span,32,axis=0).transpose(0,2,1).copy();parts.append(infer(model,torch.tensor(x))*ys+yl)
 pred=np.concatenate(parts);np.savez_compressed(O/f'{key}_prediction.npz',prediction=pred)
 errors=(pred.astype(float)-truth).reshape(21,10,929);cube=(errors**2).mean(2)
 np.testing.assert_allclose(cube,np.linalg.norm(errors,axis=2)**2/929,rtol=1e-10,atol=1e-12)
 cached[key]=cube;checks.append({'key':key,'checkpoint_sha256':r['checkpoint_sha256'],'source_replay':True,'target_error_norm':True})
 print('SCORED',key,flush=True)
policies={}
for kind in ['pls','pca','global']:
 policies[kind+'_budget']=budget[kind]
 policies[kind+'_minimum']=np.stack([cached[next(c['minimum_key'] for c in choices if c['kind']==kind and c['seed']==seed)] for seed in seeds])
np.savez_compressed(O/'comparison_cubes.npz',**policies)
draws=np.random.default_rng(2026092803).integers(0,10,(2000,10));groups={}
for label,idx in [('original3',[2,3,4]),('additional4',[0,1,5,6]),('all7',list(range(7)))]:
 metrics={};boots={}
 for name,c in policies.items():
  c=c[idx];metrics[name]={};boots[name]={}
  for group,mask in [('known',known),('unseen',~known)]:
   a=np.sqrt(c[:,mask].mean((1,2)));metrics[name][group]={'mean':float(a.mean()),'sd':float(a.std(ddof=1)),'per_seed':a.tolist()};boots[name][group]=np.sqrt(c[:,mask].mean(1)[:,draws].mean(2)).mean(0)
 contrasts={}
 for kind in ['pls','pca','global']:
  a,b=kind+'_budget',kind+'_minimum';ma,mb=metrics[a],metrics[b];g=100*(1-np.array(ma['unseen']['per_seed'])/np.array(mb['unseen']['per_seed']))
  ci=np.quantile(100*(1-boots[a]['unseen']/boots[b]['unseen']),[.025,.975])
  # Independently reconstruct the interval by explicit Run indexing.
  ca,cb=policies[a][idx],policies[b][idx]
  independent=[100*(1-np.sqrt(ca[:,~known][:,:,r].mean((1,2))).mean()/np.sqrt(cb[:,~known][:,:,r].mean((1,2))).mean()) for r in draws]
  np.testing.assert_allclose(ci,np.quantile(independent,[.025,.975]),rtol=0,atol=1e-10)
  contrasts[kind]={'unseen_gain_pct':100*(1-ma['unseen']['mean']/mb['unseen']['mean']),'known_cost_pct':100*(ma['known']['mean']/mb['known']['mean']-1),'per_seed_gain_pct':g.tolist(),'positive_seed_count':int((g>0).sum()),'ci95':ci.tolist()}
 groups[label]={'seeds':[seeds[i] for i in idx],'metrics':metrics,'contrasts':contrasts}
oldresults=read(W/'tcn_pls_attribution_20260919/results.json')
for k in ['pls','pca','global']:
 assert abs(groups['original3']['contrasts'][k]['unseen_gain_pct']-oldresults['contrasts'][k+'_budget_vs_'+k+'_minimum']['unseen_gain_pct'])<1e-10
assert all(sha(p)==h for p,h in hashes.items())
save('summary.json',{'groups':groups,'choices':choices,'new_training':0,'additional_inference':8,'interval_scope':'Run conditional on fixed seeds; bootstrap RNG2026092803'})
save('verification.json',{'passed':True,'source_replays_and_target_error_norms':checks,'source_choices_unchanged':True,'old3_gains_reproduced':True,'all9_group_contrast_intervals_independently_checked':True,'input_hashes_unchanged':True,'new_training':0})
print(json.dumps(groups['all7'],ensure_ascii=False),flush=True)
