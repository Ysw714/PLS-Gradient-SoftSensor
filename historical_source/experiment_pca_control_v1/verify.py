# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
from common_pca import *
import hashlib,pandas as pd
p=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'));s=json.loads((OUT/'selection.json').read_text(encoding='utf-8'));e=json.loads((OUT/'evaluation.json').read_text(encoding='utf-8'));checks=0
def check(v):
 global checks
 assert bool(v);checks+=1
for f,h in p['hashes'].items():check(sha(Path(f))==h)
q=np.load(OUT/'basis.npz')['pca'];check(np.allclose(q.T@q,np.eye(8),atol=1e-6))
norm=np.load(ROB/'normal_minmax.npz')
with np.load(DATA) as d:vx=torch.tensor((d['X_val'].astype('float32')-norm['x_low'])/norm['x_range'])
with np.load(OUT/'source_predictions.npz') as d:
 for seed in s['details']:
  for r in seed['candidates']:
   m=TCN_Baseline(input_dim=33,hidden_dim=64);m.load_state_dict(torch.load(Path(r['folder'])/'mean.pt',map_location='cpu',weights_only=True))
   z=base.infer(m,vx);check(np.allclose(z,d[r['key']],atol=1e-8,rtol=0));check(abs(base.mse(z,d['y'])-r['mse'])<1e-12)
   check(abs(d[r['key']+'_energy'].astype(float).mean()-r['sensitivity'])<1e-12)
  eligible=[r for r in seed['candidates'] if r['mse']<=r['bound']+1e-15];chosen=min(eligible,key=lambda r:(r['sensitivity'],r['mse'],r['strength']))
  check(chosen['key']==seed['selected']['key'])
with np.load(OUT/'predictions.npz') as d:
 for r in e['rows']:
  mask=np.isin(d['fault'],[0,1,10]);mask=mask if r['subset']=='known' else ~mask
  check(abs(base.mse(d[r['key']][mask],d['y'][mask])**.5-r['rmse'])<1e-12)
save('verification.json',dict(passed=True,checks=checks,new_fits=9,scope='Frozen dependency hashes, orthonormal PCA, all source model predictions/objective values, selected model criterion and target aggregate arithmetic.'))
print('VERIFIED',checks)
