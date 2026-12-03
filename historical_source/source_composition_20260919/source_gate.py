# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
from common import *

checks=0
for name in SETS:
    folder=O/name;s=read(folder/'source_frozen.json');assert s['complete'] and len(s['records'])==21
    with np.load(folder/'source_data.npz') as d:truth=d['val_y'];group=d['val_group']
    for row in s['records']:
        with np.load(folder/row['key']/'source_predictions.npz') as d:pred=d['prediction']
        e=pred.astype(float)-truth.astype(float)
        rm=np.stack([(e[group==g].reshape(7,469)**2).mean(1) for g in range(3)]).mean(0)
        np.testing.assert_allclose(rm,row['run_mse'],atol=1e-12,rtol=0)
        assert abs(rm.mean()-row['source_mse'])<1e-10
        assert sha(folder/row['key']/'mean.pt')==row['checkpoint_sha256'];checks+=1
    for c in s['choices']:
        rows=[r for r in s['records'] if r['seed']==c['seed'] and r['kind'] in ['erm',c['kind']]]
        base=next(r for r in rows if r['kind']=='erm')
        bound=base['source_mse']+np.std(base['run_mse'],ddof=1)/np.sqrt(7)
        chosen=min([r for r in rows if r['source_mse']<=bound+1e-15],key=lambda r:(r['energies'][c['kind']],r['source_mse'],r['strength']))
        assert chosen['key']==c['key'] and abs(bound-c['bound'])<1e-12
save(O/'source_gate_verification.json',{'passed':True,'models_checked':checks,'source_choices_verified_before_target':True,
    'frozen_hashes':{name:sha(O/name/'source_frozen.json') for name in SETS}})
print('SOURCE GATE VERIFIED',checks)
