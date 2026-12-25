"""Dimensionless 1D diffusion PINN, validated against an analytical reference."""
import json
from pathlib import Path
import torch
from torch import nn
torch.manual_seed(42);torch.set_num_threads(2)
class HeatPINN(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(2,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,1))
    def forward(self,x,t):
        return torch.sin(torch.pi*x)+t*x*(1-x)*self.net(torch.cat([x,t],1))
def run():
    m=HeatPINN();opt=torch.optim.Adam(m.parameters(),lr=.003)
    alpha=.1
    for step in range(1600):
        x=torch.rand(256,1,requires_grad=True);t=torch.rand(256,1,requires_grad=True)
        u=m(x,t);ut=torch.autograd.grad(u,t,torch.ones_like(u),create_graph=True)[0]
        ux=torch.autograd.grad(u,x,torch.ones_like(u),create_graph=True)[0]
        uxx=torch.autograd.grad(ux,x,torch.ones_like(ux),create_graph=True)[0]
        loss=(ut-alpha*uxx).square().mean();opt.zero_grad();loss.backward();opt.step()
    x,t=torch.meshgrid(torch.linspace(0,1,51),torch.linspace(0,1,51),indexing='ij')
    with torch.no_grad():
        pred=m(x.reshape(-1,1),t.reshape(-1,1)).reshape_as(x)
        exact=torch.sin(torch.pi*x)*torch.exp(-alpha*torch.pi**2*t)
        rmse=float((pred-exact).square().mean().sqrt());mae=float((pred-exact).abs().mean())
    result={'model':'HeatPINN','equation':'u_t=0.1*u_xx','domain':'dimensionless x,t in [0,1]; exact initial/boundary constraints','rmse':rmse,'mae':mae,'grid_points':2601,'last_training_residual_mse':float(loss.detach()),'scope':'Mathematical verification, not measured material validation'}
    from scripts.export_utils import save_export
    save_export('pinn',{'layers':[[l.weight.detach().numpy().tolist(),l.bias.detach().numpy().tolist()] for l in m.net if isinstance(l,nn.Linear)],'alpha':alpha})
    out=Path('artifacts');out.mkdir(exist_ok=True);(out/'pinn-report.json').write_text(json.dumps(result,indent=2));print('PINN_JSON='+json.dumps(result))
if __name__=='__main__':run()
