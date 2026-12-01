# SPDX-License-Identifier: BSL-1.0
"""Architecture-level retry: original WidthNet from standard_neural_capacity.py.
Four output heads, context-augmented inputs; fresh weights, not a loaded checkpoint.
Same standalone LP/data generation as negamix_four_head_pilot.py.
"""
from negamix_four_head_pilot import *
import negamix_four_head_pilot as pilot
class WidthNet(nn.Module):
    def __init__(self,n,outs,width=64):
        super().__init__()
        self.transformer=nn.Linear(n+1,256)
        self.h1=nn.Linear(512,width)
        self.h2=nn.Linear(width,width)
        self.heads=nn.ModuleList(nn.Linear(width,k) for k in outs)
    def forward(self,x):
        single=x.ndim==1
        if single: x=x[None,:]
        side=torch.stack((torch.zeros_like(x[:,:1]),torch.ones_like(x[:,:1])),dim=1)
        features=torch.cat((x[:,None,:].expand(-1,2,-1),side),dim=-1)
        h=self.transformer(features).clamp(0.,1.).flatten(1)
        h=self.h2(self.h1(h).clamp(0.,1.)).clamp(0.,1.)
        return [head(h)[0] if single else head(h) for head in self.heads]
class FixedReLU(nn.Module):
    def __init__(self,n,outs,width=64):
        super().__init__()
        rng=np.random.default_rng(0)
        self.register_buffer('W',torch.tensor(rng.normal(size=(n,width)),dtype=torch.float32))
        self.register_buffer('b',torch.tensor(rng.normal(size=width),dtype=torch.float32))
        self.heads=nn.ModuleList(nn.Linear(width,k) for k in outs)
    def forward(self,x):
        h=torch.relu(x@self.W+self.b)
        return [head(h) for head in self.heads]
# Keep prior data generation, split and evaluation; fit fixed readouts by LS.
import inspect
src=inspect.getsource(pilot.run)
fixed=src.replace('model=Net(', 'model=FixedReLU(')
start=fixed.index(' for e in range(120):');end=fixed.index(' with torch.no_grad():pred=',start)
fixed=fixed[:start]+''' with torch.no_grad():
  H=torch.relu(xt[tr]@model.W+model.b).numpy().astype(np.float64)
  H=np.column_stack((H,np.ones(len(H))))
  for head,z in zip(model.heads,Z):
   coeff=np.linalg.lstsq(H,z[tr].astype(np.float64),rcond=1e-10)[0]
   head.weight.copy_(torch.tensor(coeff[:-1].T,dtype=torch.float32));head.bias.copy_(torch.tensor(coeff[-1],dtype=torch.float32))
'''+fixed[end:]
ns=dict(vars(pilot),FixedReLU=FixedReLU);exec(fixed,ns);run_fixed=ns['run'];pilot.Net=WidthNet
if __name__=='__main__':
 import sys
 path=Path('/mnt/data/negamix_original_nnue_results.json');results=json.loads(path.read_text()) if path.exists() else []
 for name in sys.argv[1:] or ['MP','RPS','RPS*','KP','LP']:
  for label,run in [('WidthNet64',pilot.run),('FixedReLU64',run_fixed)]:
   print(label,name,flush=True);a=run(name);a['model']=label;results.append(a);path.write_text(json.dumps(results,indent=2))
