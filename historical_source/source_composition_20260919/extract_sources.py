# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Run in the existing pyreadr environment; extract training records only."""
from pathlib import Path
import json,time,gc,hashlib
import numpy as np
import pyreadr
O=Path(__file__).resolve().parent; ROOT=Path('<LOCAL_PATH>')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
assert not (O/'training_rows.npz').exists(),'No overwrite'
names=[f'xmeas_{i}' for i in range(1,23)]+[f'xmv_{i}' for i in range(1,12)]
paths=[ROOT/'TEP_FaultFree_Training.RData',ROOT/'TEP_Faulty_Training.RData']
meta={'files':{str(p):{'sha256':sha(p),'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns} for p in paths},'faults':[0,1,2,10,11],'runs':[1,32],'target_files_accessed':False}
(O/'extraction_protocol.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
pack={k:[] for k in ['x','y','fault','run']};start=time.perf_counter()
for path,key in zip(paths,['fault_free_training','faulty_training']):
    print('READ',path.name,flush=True)
    frame=pyreadr.read_r(str(path))[key]
    selected=frame[frame.faultNumber.isin(meta['faults'])&(frame.simulationRun<=32)].copy()
    del frame;gc.collect()
    for (fault,run),g in selected.groupby(['faultNumber','simulationRun'],sort=True):
        g=g.sort_values('sample');np.testing.assert_array_equal(g['sample'],np.arange(1,501))
        pack['x'].append(g[names].to_numpy(dtype=float));pack['y'].append(g['xmeas_35'].to_numpy(dtype=float))
        pack['fault'].append(int(fault));pack['run'].append(int(run))
    del selected;gc.collect();print('EXTRACTED',len(pack['run']),flush=True)
assert len(pack['run'])==160
np.savez_compressed(O/'training_rows.npz',**{k:np.asarray(v) for k,v in pack.items()},features=np.asarray(names))
meta.update({'output_sha256':sha(O/'training_rows.npz'),'trajectories':160,'seconds':time.perf_counter()-start})
(O/'extraction.json').write_text(json.dumps(meta,indent=2),encoding='utf-8');print('COMPLETE',meta['seconds'],flush=True)
