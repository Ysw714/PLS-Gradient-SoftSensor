# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
from common_a import *
from torch import nn
b=np.load(OUT/'basis.npz');q=torch.tensor(b['quality'],dtype=torch.float64)
torch.testing.assert_close(q.T@q,torch.eye(q.shape[1],dtype=q.dtype),rtol=1e-6,atol=1e-6)
class Linear(nn.Module):
    def __init__(self):
        super().__init__();self.w=nn.Parameter(torch.linspace(-.2,.2,231,dtype=torch.float64))
    def forward(self,x):return (x[:,-7:,:].reshape(len(x),-1)@self.w).unsqueeze(1)
m=Linear();x=torch.randn(3,32,33,dtype=torch.float64,requires_grad=True)
pen=sensitivity(m,x,q);res=m.w-(m.w@q)@q.T
torch.testing.assert_close(pen,res.square().sum()/(231-q.shape[1]))
gradient=torch.autograd.grad(pen,m.w)[0]
# P float32 storage yields near-projector; use exact I-QQ' formula for analytic gradient.
proj=torch.eye(231,dtype=q.dtype)-q@q.T
expected=2*proj@proj@m.w/(231-q.shape[1]);torch.testing.assert_close(gradient,expected)
with torch.no_grad():m.w.copy_(q[:,0])
assert float(sensitivity(m,x,q).detach())<1e-14
assert float(sensitivity(m,x,None).detach())>0
# Actual nonlinear TCN parameter derivative of the Jacobian penalty, in double precision.
torch.manual_seed(42);m=TCN_Baseline(input_dim=33,hidden_dim=64).double().eval()
x=torch.randn(2,32,33,dtype=torch.float64,requires_grad=True)
z=m(x);dx=torch.autograd.grad(z.sum(),x,retain_graph=True)[0]
assert torch.count_nonzero(dx[:,:-7])==0
pen=sensitivity(m,x,q);param=m.regressor[2].weight
analytic=torch.autograd.grad(pen,param)[0][0,0].item();initial=param[0,0].item();values=[]
for sign in [-1,1]:
    with torch.no_grad():param[0,0]=initial+sign*1e-4
    values.append(float(sensitivity(m,x,q).detach()))
with torch.no_grad():param[0,0]=initial
numerical=(values[1]-values[0])/2e-4
assert abs(numerical-analytic)<1e-9
save('checks.json',dict(passed=True,orthonormal_basis=True,linear_penalty_and_parameter_gradient=True,
    protected_direction_unpenalized=True,TCN_receptive_field7_verified=True,second_derivative_check=dict(analytic=analytic,numerical=numerical),no_optimizer_step=True))
print('CHECKS PASSED',flush=True)
