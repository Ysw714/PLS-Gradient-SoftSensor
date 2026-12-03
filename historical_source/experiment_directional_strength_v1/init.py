# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
from common_strength import *
assert not (OUT/'protocol.json').exists()
old=json.loads((PREV/'training_complete.json').read_text(encoding='utf-8'))
records=old['records'];assert len(records)==8
files=[DATA,OLD/'basis.npz',ROB/'normal_minmax.npz',ROB/'objectives.py',OLD/'common_a.py',PREV/'train.py',PREV/'confirmation_rows.npz']
for r in records:
    for rule in ['mean','worst']:
        f=Path(r['folder'])/(rule+'.pt');assert sha(f)==r['hashes'][rule];files.append(f)
save('protocol.json',dict(question='Does protecting PLS directions add value beyond general/partial input sensitivity regularization across a fixed strength grid?',
    seeds_train=[43,44],kinds=['global','random','quality'],new_strengths=[.1,10.],grid=[0.,.1,1.,10.],
    reuse=records,training=json.loads((PREV/'protocol.json').read_text(encoding='utf-8'))['training'],
    source='Same source Normal/F1/F10 training Run1-25, validation26-32; frozen normal-training MinMax and PLS/random rank8 bases.',
    target='Previously examined Testing Run101-110 all21 backgrounds: development evaluation, NOT blind confirmation. No new target data.',
    selection='PRIMARY mean source-validation MSE chooses epoch and strength including baseline0, tie prefers0. SECONDARY worst source group score; early stop still mean. All selection frozen before evaluating new target predictions.',
    diagnostics='Mean-checkpoint full source-validation gradients; total and fixed PLS-parallel/complement energy. Fixed balanced 96 samples/group finite differences, unit directions, radius .001 and .01 in normalized last7x33 coordinates. No unchanged-label robustness claims.',
    interpretation='Compare tradeoffs graphically, no target-based strength selection, no claim exact sensitivity matching; 2 seeds,1 random subspace; no nonlinear fusion or original-model modification.',
    hashes={str(f):sha(f) for f in files}))
# Retain the exact old training loop; only expose strength and new output names.
s=(PREV/'train.py').read_text(encoding='utf-8')
s=s.replace('from common_confirm import *','from common_strength import *')
s=s[:s.index('pipeline=[]')]
s=s.replace("    for kind in p['kinds']:","    for kind,strength in [(k,l) for k in p['kinds'] for l in p['new_strengths']]:")
s=s.replace("folder=OUT/f'{kind}_{seed}'","folder=OUT/f'{kind}_{seed}_lambda{strength:g}'")
s=s.replace('total=loss+penalty;','total=loss+strength*penalty;')
s=s.replace("rec=dict(seed=seed,kind=kind,","rec=dict(seed=seed,kind=kind,strength=strength,")
s=s.replace('total=8','total=12')
s=s.replace("print(kind,seed,ep,","print(kind,seed,strength,ep,")
s += '''\ncombined=[dict(r,strength=0. if r['kind']=='baseline' else 1.) for r in p['reuse']]+records
selected=[]
for seed in p['seeds_train']:
    for rule in ['mean','worst']:
        for kind in p['kinds']:
            candidates=[r for r in combined if r['seed']==seed and r['kind'] in ['baseline',kind]]
            winner=min(candidates,key=lambda r:(r[rule+'_score'],r['strength']))
            selected.append(dict(seed=seed,rule=rule,method=kind,chosen_kind=winner['kind'],strength=winner['strength'],folder=winner['folder'],score=winner[rule+'_score']))
assert len(records)==12
assert all(sha(Path(f))==h for f,h in p['hashes'].items())
save('training_complete.json',dict(records=combined,new_fits=12,selected=selected,original_files_unchanged=True))
print('ALL TRAINING COMPLETE',flush=True)
'''
(OUT/'train.py').write_text(s,encoding='utf-8')
print('Protocol fixed, 8 existing models verified, exact loop retained.')
