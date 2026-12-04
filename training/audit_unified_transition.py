# SPDX-License-Identifier: BSL-1.0
"""Isolated coherent transition fit on an exact two-decision game."""
import json
import numpy as np
import torch
from unified_calibration import CONTEXTS,transition_supervision

def fit(labels, weights):
    torch.manual_seed(0)
    # Shared trunk, with a different context coordinate at each forward.
    coords=torch.eye(len(CONTEXTS),dtype=torch.float64)
    layer=torch.nn.Linear(len(CONTEXTS),4,dtype=torch.float64)
    adam=torch.optim.Adam(layer.parameters(),lr=.03)
    target=torch.tensor(np.stack([labels[k] for k in CONTEXTS]),dtype=torch.float64)
    w=torch.tensor(weights,dtype=torch.float64)
    for _ in range(256):
        out=layer(coords).reshape(-1,2,2).log_softmax(-1)
        loss=-(target*out*w[None,:,None]).sum()/(len(CONTEXTS)*w.sum())
        adam.zero_grad()
        loss.backward()
        adam.step()
    with torch.no_grad():
        p=layer(coords).reshape(-1,2,2).softmax(-1).numpy()
    return dict(policies=p.tolist(),exact_half_nashconv=(.5*p[:,0,0]*p[:,1,1]).tolist(),
                final_cross_entropy=float(loss.detach()),adam_steps=256)

if __name__=='__main__':
    torch.set_num_threads(1)
    first=np.array([[1.,0.],[1.,0.]])
    second=np.array([[0.,1.],[0.,1.]])
    plans,mass=transition_supervision(first,second,[(-1,-1),(0,0)],.5,CONTEXTS)
    comparison={k:(first+second)/2 for k in CONTEXTS}
    print(json.dumps(dict(contexts=CONTEXTS,mass=mass.tolist(),
        coherent=fit(plans,mass),behaviour_blend=fit(comparison,mass)),indent=2))
