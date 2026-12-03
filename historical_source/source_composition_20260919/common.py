# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
import sys,json,hashlib,time,random
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np
import torch
O=Path(__file__).resolve().parent;W=O.parent
sys.path.insert(0,str(W/'experiment_backbone_fit_v1'))
from backbones import make_model
sys.path.insert(0,str(W/'experiment_robust_tcn_v1'))
from objectives import robust_loss
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
SETS={'S1':[0,1,11],'S2':[0,2,10]}
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for a in iter(lambda:f.read(4*1024*1024),b''):h.update(a)
    return h.hexdigest()
def model(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);return make_model('tcn7')
def state_hash(m):return hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in m.state_dict().values())).hexdigest()
def infer(m,x):
    m.eval()
    with torch.inference_mode():return np.concatenate([m(x[i:i+256]).numpy().ravel() for i in range(0,len(x),256)])
def mse(a,b):return float(np.mean((a.astype(float)-b.astype(float))**2))
def energy(m,x,q,graph=False):
    g=torch.autograd.grad(m(x).sum(),x,create_graph=graph)[0][:,-7:].reshape(len(x),231)
    return (g-(g@q)@q.T).square().sum(1)/(231-q.shape[1])
def log(folder,*a):
    line=' '.join(map(str,a));print(line,flush=True)
    with (folder/'progress.log').open('a',encoding='utf-8') as f:f.write(line+'\n')
