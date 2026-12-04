# SPDX-License-Identifier: BSL-1.0
"""Read-only, one-fit LD6 B-to-C handoff audit."""
import argparse
from dataclasses import replace
import gc
import hashlib
import json
from pathlib import Path
import pickle
import random

import numpy as np
import torch

from calibration_neural import resume_metadata
from calibration_state import CONTEXTS, load, verified
from generic_neural_tree import forward
from nnue_capacity_ladder import make_run
from nnue_loop import ClosedLoop, Experiment, snapshot_targets


METRICS = ('exact_current', 'exact_average', 'teacher_average', 'teacher_untrembled', *CONTEXTS)


def checksum(value):
    return hashlib.sha256(value).hexdigest()


def rng():
    return dict(python=checksum(pickle.dumps(random.getstate())),
                numpy=checksum(pickle.dumps(np.random.get_state())),
                torch=checksum(torch.random.get_rng_state().numpy().tobytes()))


def digest(value):
    def canonical(x):
        if isinstance(x, torch.Tensor):
            return canonical(x.detach().cpu().numpy())
        if isinstance(x, np.ndarray):
            return (str(x.dtype), x.shape, checksum(x.tobytes()))
        if isinstance(x, dict):
            return {k: canonical(v) for k, v in x.items()}
        if isinstance(x, (tuple, list)):
            return tuple(canonical(y) for y in x)
        return x
    return checksum(pickle.dumps(canonical(value)))


def clocks(run):
    return dict(teacher_rounds=run.rounds, lifetime_fits=run.fits_done,
                schedule_rounds=run.schedule_rounds, playing_adam_steps=run.fitter.adam_steps,
                proposal_counter=run.adam_steps)


def optimizers(run):
    return dict(playing={k: getattr(run.fitter,k).state_dict() for k in ('full','sparse')},
                proposal={label: {k:o.state_dict() for k,o in group.items()}
                          for label,group in run.optimizers.items()})


def stability(run):
    return dict(strategic=[digest(x) for x in run.state], playing=digest(run.playing.state_dict()),
                playing_adam=digest(optimizers(run)['playing']), clocks=clocks(run),
                proposal=None if run.current_net is None else digest(run.current_net.state_dict()),
                proposal_optimizer_keys=list(run.optimizers), rng=rng())


def restored(cfg, seed, phase, checkpoint):
    original_rng = rng()
    run, base = make_run('ld6', seed, tuple(cfg['width']), cfg['formulation'], cfg['arm'],
                         Experiment('ld6', seed, 'sparse', 128, adam='persistent'))
    init_rng = rng()
    initial_proposal = digest(run.current_net.state_dict())
    run.setup = run.fitter.setup = replace(base, phase=phase)
    run.snapshot = run.last_deployed = None
    saved = run.restore(checkpoint, fork=phase != 'B')
    resume_metadata(run,saved['progress'])
    return run, saved, dict(rng_before_creation=original_rng, rng_after_creation=init_rng,
                            rng_after_restore=rng(), initial_proposal_parameters=initial_proposal)


def metrics(run):
    previous = run.last_deployed
    row = run.metrics()
    run.last_deployed = previous
    return {key:row[key] for key in METRICS}


def proposal_difference(run, exact, proposed):
    tree = run.game.tree
    _, owners, info, chance, *_ = tree
    keep = owners >= 0
    reach = forward(exact, tree)
    weights = np.bincount(info[keep],weights=(chance*reach[:,0]*reach[:,1])[keep],minlength=len(exact))
    tv = .5*np.abs(exact-proposed).sum(axis=1)
    worst = int(tv.argmax())
    return dict(unweighted_tv=float(tv.mean()), reach_weighted_tv=float(np.average(tv,weights=weights)),
                max_tv=float(tv[worst]), max_reached_tv=float(tv[weights>0].max()),
                worst_information_set=worst, worst_row_observation_channel=run.game.game.groups[worst].tolist(),
                worst_row_reach=float(weights[worst]), max_action_difference=float(np.abs(exact-proposed).max()),
                histories_weighted=int(keep.sum()))


def split_fit(run, proposed, fit_proposal):
    run.fits_done += 1
    run.schedule_rounds += run.cfg.batch
    run.state[0][:] = proposed
    result = {'proposal_inserted': metrics(run)}
    end = run.rounds + run.cfg.batch
    run.backend.advance(run.state,run.rounds,end)
    run.rounds = end
    run.training_passes += run.backend.passes_per_round*run.cfg.batch
    result['teacher_updated'] = metrics(run)
    result['teacher_state'] = [digest(x) for x in run.state]
    if fit_proposal:
        ClosedLoop.fit(run,run.current_net,run.state[0],'current')
        result['proposal_fit'] = metrics(run)
        result['next_proposal'] = proposal_difference(run,run.state[0],run.read(run.current_net))
    snapshot = snapshot_targets(run.game,run.snapshot_policy(),run.setup.tremble,run.setup)
    run.last_update = run.fitter.fit(snapshot.tensors(run.game),run.schedule_rounds,run.setup.playing_steps)
    run.snapshot = snapshot
    result['playing_fit'] = metrics(run)
    result['final_clocks'] = clocks(run)
    result['playing_digest'] = digest(run.playing.state_dict())
    return result


def compare_metrics(first, second):
    return {k: abs(first[k]-second[k]) for k in first}


def audit_seed(cfg, seed, checkpoint, saved_c_first):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    run, saved, b_init = restored(cfg,seed,'B',checkpoint)
    b_state = stability(run)
    b_before = metrics(run)
    b_error = compare_metrics(b_before,saved['progress'])
    assert max(b_error.values()) <= 1e-12
    b = split_fit(run,run.state[0].copy(),False)
    saved_proposal = dict(present=saved['current'] is not None,
                          parameter_digest=None if saved['current'] is None else digest(saved['current']),
                          optimizer_keys=list(saved['optimizers']))
    checkpoint_keys = sorted(saved)
    del run, saved
    gc.collect()

    run, saved, c_init = restored(cfg,seed,'C',checkpoint)
    c_state = stability(run)
    if saved_proposal['present']:
        assert c_state['proposal'] == saved_proposal['parameter_digest']
    proposal_before_fit = dict(matches_fresh_initialization=c_state['proposal']==c_init['initial_proposal_parameters'],
                               matches_saved_proposal=c_state['proposal']==saved_proposal['parameter_digest'])
    for key in ('strategic','playing','playing_adam','clocks'):
        assert b_state[key] == c_state[key], key
    assert c_init['rng_after_creation'] == c_init['rng_after_restore']
    c_before = metrics(run)
    c_error = compare_metrics(c_before,b_before)
    assert max(c_error.values()) <= 1e-12
    original = run.state[0].copy()
    fresh = run.read(run.current_net)
    fresh_gap = proposal_difference(run,original,fresh)
    c = split_fit(run,fresh,True)
    c_error_against_trace = compare_metrics(c['playing_fit'],saved_c_first)
    assert max(c_error_against_trace.values()) <= 1e-12
    del run,saved
    gc.collect()

    run, _, _ = restored(cfg,seed,'C',checkpoint)
    exact = split_fit(run,run.state[0].copy(),True)
    assert b['teacher_state'] == exact['teacher_state']
    assert b['playing_digest'] == exact['playing_digest']
    return dict(b_checkpoint_metrics=b_before,b_reproduction_absolute_error=b_error,
                c_zero_update=c_before,c_zero_update_absolute_error=c_error,
                checkpoint_keys=checkpoint_keys,saved_proposal=saved_proposal,proposal_before_fit=proposal_before_fit,
                b_state=b_state,c_state=c_state,
                b_initialization=b_init,c_initialization=c_init,fresh_proposal_gap=fresh_gap,
                b_continuation=b,c_fresh=c,c_exact_first_injection=exact,
                c_fresh_first_fit_vs_archived_trace_absolute_error=c_error_against_trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path)
    parser.add_argument('b_matrix',type=Path)
    parser.add_argument('c_matrix',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    registered_b = load(args.b_matrix)['games']['ld6']['B']
    registered_c = load(args.c_matrix)['games']['ld6']['C']
    assert registered_b['status'] == 'Certified'
    cfg = registered_b['identity']['config']
    results = {}
    for seed in ('0','42'):
        evidence = registered_b['seeds'][seed]['artifact']
        b = verified(args.runs,evidence)
        c = verified(args.runs,registered_c['seeds'][seed]['artifact'])
        first = load(c.parent/'fit-000001.json')
        results[seed] = dict(source=evidence, **audit_seed(cfg,int(seed),b,first))
        verified(args.runs,evidence)
    print(json.dumps(results,sort_keys=True,allow_nan=False),flush=True)


if __name__ == '__main__':
    main()
