# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
import torch,json
from pathlib import Path
from objectives import robust_loss
g=torch.tensor([0,0,1,1,2,2]);z=torch.tensor([.1,.3,.2,.8,.4,1.2],dtype=torch.float64,requires_grad=True)
la=torch.full((3,),-torch.log(torch.tensor(3.,dtype=torch.float64)));n=torch.full((3,),11725.,dtype=torch.float64)
loss,q,ess,r=robust_loss(z,g,la,'ERM',0,n)
torch.testing.assert_close(loss,z.mean())
grad=torch.autograd.grad(loss,z)[0];torch.testing.assert_close(grad,torch.full_like(z,1/6))
loss,q,ess,r=robust_loss(z,g,la,'2D_GDRO',.1,n)
expected_r=torch.stack([(z[g==k].detach().softmax(0)*z[g==k]).sum() for k in range(3)])
expected_q=(la+.1*expected_r.detach()).softmax(0)
torch.testing.assert_close(q.exp(),expected_q)
expected_grad=torch.cat([expected_q[k]*z[g==k].detach().softmax(0) for k in range(3)])
torch.testing.assert_close(torch.autograd.grad(loss,z)[0],expected_grad)
assert q.exp()[2]>q.exp()[0] and torch.all((ess>0)&(ess<=1))
equal=torch.ones(6,dtype=torch.float64,requires_grad=True)
for method in ['GDRO','2D_GDRO']:
    loss,q,ess,r=robust_loss(equal,g,la,method,.1,n)
    torch.testing.assert_close(loss,torch.tensor(1.,dtype=torch.float64));torch.testing.assert_close(q.exp(),torch.full_like(q,1/3))
out=dict(passed=True,ERM_matches_mean_and_gradient=True,weighted_expectation_and_detached_gradient=True,
    larger_risk_receives_more_mass=True,equal_group_C_cancels=True,uniform_losses_reduce_to_uniform_weights=True)
(Path(__file__).parent/'objective_checks.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(out)
