# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
import sys,json
from pathlib import Path
sys.dont_write_bytecode=True
OUT=Path(__file__).resolve().parent;ROB=OUT.parent/'experiment_robust_tcn_v1';P=OUT.parent/'experiment_unseen33_v1'
sys.path.insert(0,str(P));sys.path.insert(0,str(ROB))
import common as base
from common import np,torch,TCN_Baseline,DATA,sha
from objectives import robust_loss
def save(n,o):(OUT/n).write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sensitivity(m,x,q):
    z=m(x).ravel()
    gradient=torch.autograd.grad(z.sum(),x,create_graph=True)[0][:,-7:,:].reshape(len(x),-1)
    residual=gradient if q is None else gradient-(gradient@q)@q.T
    dim=gradient.shape[1]-(0 if q is None else q.shape[1])
    return residual.square().sum(1).mean()/dim
