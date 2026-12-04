# SPDX-License-Identifier: BSL-1.0
"""Calibrate LD4 with the certified LD6 phase recipes and strict paired gates."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from statistics import median
from time import perf_counter

from calibration_neural import run_seed
from calibration_state import CONTEXTS, SEEDS, WINDOW, component, identifier, load, paired_gate, verified, write

TARGET = .001
CAPS = {'A':320, 'B':96, 'C':32, 'D':32, 'E':32}
CONFIG = {'game':'ld4', 'width':[256,64], 'formulation':'negamix', 'arm':'equal',
          'optimizer':'pdcfr+', 'recipe':'ld6-transfer-v1'}


def fit_seed(stage, seed, root, teacher, parent, identity):
    dest = root/stage/str(seed)
    if stage in ('C','D','E'):
        from ld4_tiny import run_tiny
        return run_tiny(CONFIG, stage, seed, dest, root, parent, identity)
    config = dict(CONFIG, teacher_root=str(root))
    return run_seed(config, stage, seed, dest, root, teacher, parent, CONTEXTS,
                    TARGET, WINDOW, CAPS[stage], identity)


def phase(root, stage, teacher, upstream, parents, workers):
    started = perf_counter()
    key = dict(config=CONFIG, stage=stage, threshold=TARGET, window=WINDOW,
               teacher=component(teacher,root), prior=identifier(upstream))
    inputs = []
    for seed in SEEDS:
        parent = parents.get(seed)
        key_seed = dict(rung=key, seed=seed, input=component(parent,root) if parent else None)
        inputs.append((stage,seed,root,teacher,parent,key_seed))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = {args[1]:pool.submit(fit_seed,*args) for args in inputs}
        results, logs = {}, {}
        for seed in SEEDS:
            results[seed], logs[seed] = futures[seed].result()
    paired = paired_gate(logs, CONTEXTS, TARGET)
    passed = paired['passed'] and all(row.get('accepted',True) for s in SEEDS for row in logs[s][-WINDOW:])
    record = dict(status='Certified' if passed else 'Failed gate', identity=key, paired=paired,
                  seconds=perf_counter()-started, seeds={})
    for seed in SEEDS:
        rows = logs[seed]
        last = rows[-1]
        prior_round = 0 if stage=='B' else upstream.get('seeds',{}).get(str(seed),{}).get('teacher_rounds',0)
        if stage=='A':
            prior_round = last['rounds']
        prior_adam = upstream.get('seeds',{}).get(str(seed),{}).get('playing_adam_steps',0)
        prior_proposal = upstream.get('seeds',{}).get(str(seed),{}).get('proposal_adam_steps',0)
        public = 256
        new_adam = last['adam_steps']-prior_adam
        new_proposal = last['proposal_adam_steps']-prior_proposal
        record['seeds'][str(seed)] = dict(
            checkpoint=results[seed]['artifact'], fits=len(rows),
            endpoint={k:last[k]*1000 for k in CONTEXTS},
            window_max={k:max(row[k] for row in rows[-WINDOW:])*1000 for k in CONTEXTS},
            window_median={k:median(row[k] for row in rows[-WINDOW:])*1000 for k in CONTEXTS},
            playing_adam_steps=last['adam_steps'],proposal_adam_steps=last['proposal_adam_steps'],
            teacher_rounds=last['rounds'], strategic_updates=last['rounds']-prior_round,
            playing_examples=public*new_adam, proposal_examples=public*new_proposal,
            weighted_forward_rows=public*new_adam*(2 if stage in 'ABC' else 1),
            teacher_average_milli=last['exact_average']*1000)
    write(root/stage/'result.json',record)
    print(stage,record['status'],[(s,r['endpoint'],r['fits']) for s,r in record['seeds'].items()],flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--through',choices='ABCDE',default='E')
    parser.add_argument('--workers',type=int,choices=(1,2),default=2)
    args = parser.parse_args()
    root = args.output.resolve()
    g0 = load(root/'reference.json')
    assert g0['profiles']['lp']['repository_exploit'] < 1e-9
    cfr,pdcfr = (load(root/method/'run.json') for method in ('cfr+','pdcfr+'))
    assert cfr['final_average'] < TARGET and pdcfr['final_average'] < TARGET
    teacher = root/'pdcfr+'/'final.npz'
    upstream = dict(status='Certified',game='ld4',target=TARGET,
                    reference=component(root/'reference.json',root),teacher=component(teacher,root))
    parents = {}
    for stage in 'ABCDE':
        path = root/stage/'result.json'
        if path.exists():
            record = load(path)
            assert record['identity']['prior']==identifier(upstream)
        else:
            record = phase(root, stage, teacher, upstream, parents, args.workers)
        if record['status'] != 'Certified' or stage==args.through:
            break
        upstream = record
        parents = {int(s):verified(root,r['checkpoint']) for s,r in record['seeds'].items()}


if __name__ == '__main__':
    main()
