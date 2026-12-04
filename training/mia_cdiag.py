# SPDX-License-Identifier: BSL-1.0
"""Mia C diagnosis, arms 1 and 3 (no training; reads a copy of a B-certified checkpoint, writes JSON).
Arm 1: learned vs exact Bayesian beliefs per public state (row), TV and KL, under occupancy (entry reach x
public mass), counterfactual (local public mass, no prior reach) and rare-state (occupancy < 1e-4) views;
exploitability attribution by per-Markov-state swap (exact own-Bayes beliefs substituted in that state only).
Arm 3: b = (1-lam) exact + lam learned, lam in {0,.25,.5,.75,1}, same weights.
'exact' = Bayes beliefs of the network's own policy (deployment-consistent); teacher-belief error also reported.
Usage: mia_cdiag.py CHECKPOINT SEED OUT.json"""
import json, sys
import torch
from audit_mia_calibration import entry_reaches, measures
from mia_completion import load
from mia_nnue import Encoder, forward_chunks
from mia_nnue_loop import snapshot_values
from mia_autonomous import Learner
from mia_phase import mbb
from mia_value_phase_a import network
from negamix_nnue import distribution_kl

torch.set_num_threads(1)
path, seed, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3]
st = load(path); enc = Encoder()
model = network(enc, st['width'], seed); model.load_state_dict(st['model']); model.eval()
L = Learner('bh', 'depth-first')
L.tables, L.clocks, L.values, L.account = (st['learner'][k] for k in ('tables', 'clocks', 'values', 'account'))
avg = L.profiles(True); target = enc.targets(avg, snapshot_values(avg))
public, _ = measures(enc, avg, target)
with torch.no_grad():
    snap = forward_chunks(enc, model, target.belief)
    own = enc.beliefs(enc.decode(snap['policy']))
    learned = forward_chunks(enc, model, None)['learned_ranges']
    reach = torch.tensor([entry_reaches(avg)[k] for k, _, _ in enc.rows], dtype=torch.float64)
occ = (reach * public.double()); cf = public.double()
def err(ref):
    tv = .5 * (learned[:, 0] - ref[:, 0]).abs().sum(-1).double()
    kl = distribution_kl(ref[:, 0], learned[:, 0]).double()
    return tv, kl
res = dict(checkpoint=path, seed=seed, rows=len(enc.rows))
for name, ref in (('own_bayes', own), ('teacher', target.belief)):
    tv, kl = err(ref)
    r = {}
    for wn, w in (('occupancy', occ), ('counterfactual', cf)):
        m = w > 0
        r[wn] = dict(tv=float((tv * w)[m].sum() / w.sum()), kl=float((kl * w)[m].sum() / w.sum()))
    rare = (cf > 0) & (occ < 1e-4)
    r['rare'] = dict(rows=int(rare.sum()), tv_mean=float(tv[rare].mean()) if rare.any() else None,
                     tv_max=float(tv[rare].max()) if rare.any() else None, kl_mean=float(kl[rare].mean()) if rare.any() else None)
    live = cf > 0
    r['common'] = dict(rows=int((live & ~rare).sum()), tv_mean=float(tv[live & ~rare].mean()))
    top = torch.argsort(tv * live, descending=True)[:15]
    r['worst_rows'] = [dict(row=str(enc.rows[i]), tv=float(tv[i]), kl=float(kl[i]), occupancy=float(occ[i]),
                            public=float(cf[i])) for i in top.tolist()]
    res['belief_error_vs_' + name] = r
print(json.dumps({k: v for k, v in res['belief_error_vs_own_bayes'].items() if k != 'worst_rows'}), flush=True)
def expl(b):
    with torch.no_grad():
        return mbb(enc.decode(forward_chunks(enc, model, b)['policy']))
lam = {}
for l in (0., .25, .5, .75, 1.):
    b = (1 - l) * own + l * learned
    lam[str(l)] = expl(b); print('lambda', l, lam[str(l)], flush=True)
res['interpolation_exact_is_own_bayes'] = lam
lam_t = {}
for l in (0., .5, 1.):
    lam_t[str(l)] = expl((1 - l) * target.belief + l * learned)
res['interpolation_exact_is_teacher'] = lam_t
# exploitability attribution: substitute exact beliefs for one Markov state at a time into the learned context
base = lam['1.0']; keys = sorted({k for k, _, _ in enc.rows})
swap = []
for k in keys:
    m = torch.tensor([kk == k for kk, _, _ in enc.rows])
    b = learned.clone(); b[m] = own[m]
    e = expl(b)
    swap.append(dict(state=str(k), rows=int(m.sum()), occupancy=float(reach[m][0]), learned_mbb=base,
                     fixed_mbb=e, reduction=base - e))
swap.sort(key=lambda x: -x['reduction'])
res['swap_one_state'] = swap
print('top swaps', swap[:6], flush=True)
json.dump(res, open(outp, 'w'), indent=1)
