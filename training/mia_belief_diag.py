# SPDX-License-Identifier: BSL-1.0
"""Diagnostic: belief head alone (trunk, policy and value frozen) fitted to the frozen B-certified teacher target.
Separates belief-head representational capacity from the optimization budget of the C recipe.
Usage: mia_belief_diag.py PARENT SEED LR STEPS [--trunk]   (--trunk: also unfreeze the shared trunk)."""
import json, sys
import torch
from audit_mia_calibration import expected_sum, measures, terms
from mia_completion import load
from mia_nnue import Encoder, deployment_outputs
from mia_nnue_loop import snapshot_values
from mia_autonomous import Learner
from mia_phase import mbb
from mia_value_phase_a import network

parent, seed, lr, steps = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
trunk = '--trunk' in sys.argv
torch.set_num_threads(1)
st = load(parent); enc = Encoder()
model = network(enc, st['width'], seed); model.load_state_dict(st['model'])
L = Learner('bh', 'depth-first')
L.tables, L.clocks, L.values, L.account = (st['learner'][k] for k in ('tables', 'clocks', 'values', 'account'))
avg = L.profiles(True); target = enc.targets(avg, snapshot_values(avg))
public, _ = measures(enc, avg, target)
B = 384; bd = float(expected_sum(public, enc)) * B
for n, p in model.named_parameters():
    p.requires_grad = n.startswith('belief') or (trunk and not n.startswith(('strategic', 'value', 'policy')))
params = [p for p in model.parameters() if p.requires_grad]
if not trunk:
    model.belief.register_forward_pre_hook(lambda m, i: (i[0].detach(),))
opt = torch.optim.Adam(params, lr=lr)
rng = torch.Generator().manual_seed(seed)
print(json.dumps(dict(trainable=[n for n, p in model.named_parameters() if p.requires_grad],
                      n=sum(p.numel() for p in params))), flush=True)
for k in range(steps + 1):
    if k % (steps // 8) == 0:
        with torch.no_grad():
            out = deployment_outputs(enc, model, target)
        print(json.dumps(dict(step=k, **{c: mbb(enc.decode(o['policy'])) for c, o in out.items()})), flush=True)
    if k == steps:
        break
    ids = torch.cat([r[torch.randint(len(r), (B,), generator=rng)] for r in (enc.roller_indices, enc.receiver_indices)])
    loss = terms(model, enc, ids, target, None, public, None, bd, 1.)['belief']
    opt.zero_grad(); loss.backward(); opt.step()
