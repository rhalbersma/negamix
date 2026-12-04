# SPDX-License-Identifier: BSL-1.0
"""Generic checkpointed orchestration with an independent certification observer."""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from statistics import median

PHASES = tuple('ABCDE')
CONTEXTS = ('teacher_conditioned', 'autonomous_own', 'autonomous_learned')


@dataclass(frozen=True)
class Config:
    teacher_bootstrap_rounds: int = 4096
    rounds_per_fit: int = 17
    adam_steps: int = 128
    max_fits: int = 320
    trust_tv: float = 1 / 4096
    backoff: float = 0.5
    max_backtracks: int = 4
    require_monotone_merit: bool = False


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def streak(rows, contexts, threshold, steps):
    """The observer's scores never determine fit size or proposal admission."""
    tail = rows[-32:]
    if len(tail) != 32:
        return None
    if any(not row['accepted'] for row in tail):
        return None
    if any(b['fit'] != a['fit'] + 1 or b['adam'] != a['adam'] + steps
           for a, b in zip(tail, tail[1:])):
        return None
    if any(not math.isfinite(r['scores'][k]) or not 0 <= r['scores'][k] < threshold
           for r in tail for k in contexts):
        return None
    return dict(first=tail[0]['fit'], last=tail[-1]['fit'],
                maximum={k:max(r['scores'][k] for r in tail) for k in contexts},
                median={k:median(r['scores'][k] for r in tail) for k in contexts},
                endpoint=tail[-1]['scores'])


def proposal_scale(current, proposal, trust_tv):
    """Cap max row TV of the Played policy substitution, independently of exact BR."""
    import numpy as np
    worst = float((.5 * np.abs(proposal-current).sum(1)).max(initial=0.))
    return min(1., trust_tv/worst) if worst else 1.


def calibrate(adapter_factory, output, identity, threshold, evaluate, config=Config(), through='E'):
    """Adapter owns neural and solver state; the journal only names immutable checkpoints.

    Protocol: enter, fit, save, restore. fit must return accepted, adam and diagnostics.
    evaluate is an independent, read-only observer. Only its sustained gate promotes a phase.
    """
    if not math.isfinite(threshold) or threshold <= 0 or through not in PHASES:
        raise ValueError('invalid calibration gate')
    if config.adam_steps != 128 or config.max_fits < 32:
        raise ValueError('certification requires 128 Adam steps and 32 consecutive fits')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    file = output/'journal.json'
    key = dict(adapter=identity, config=asdict(config), threshold=threshold, required=list(CONTEXTS))
    journal = json.loads(file.read_text()) if file.exists() else {'identity':key,'phases':{}}
    if journal['identity'] != key:
        raise ValueError('resume identity mismatch')
    adapters = {}
    for seed in (0,42):
        adapter = adapters[seed] = adapter_factory(seed,config)
        for previous in reversed(list(journal['phases'].values())):
            rows = previous['seeds'].get(str(seed),[])
            if rows:
                checkpoint = output/rows[-1]['checkpoint']
                if digest(checkpoint) != rows[-1]['sha256']:
                    raise ValueError('checkpoint checksum mismatch')
                adapter.restore(checkpoint)
                break
    for phase in PHASES:
        phase_record = journal['phases'].setdefault(phase,{'status':'Running','seeds':{},'gates':{}})
        if phase_record['status'] != 'Certified':
            for seed, adapter in adapters.items():
                rows = phase_record['seeds'].setdefault(str(seed),[])
                if not rows:
                    adapter.enter(phase)
                for fit in range(len(rows)+1,config.max_fits+1):
                    if streak(rows,CONTEXTS,threshold,config.adam_steps) or (rows and not rows[-1]['accepted']):
                        break
                    metrics = adapter.fit()
                    scores = evaluate(adapter)
                    name = f'{phase}-{seed}-{fit:04}.pt.gz'
                    adapter.save(output/name)
                    rows.append(dict(fit=fit, checkpoint=name,sha256=digest(output/name),
                                     scores=scores,**metrics))
                    write(file,journal)
                phase_record['gates'][str(seed)] = streak(rows,CONTEXTS,threshold,config.adam_steps)
            phase_record['status'] = 'Certified' if all(phase_record['gates'].values()) else 'Failed gate'
            write(file,journal)
        if phase_record['status'] != 'Certified' or phase == through:
            break
    return journal


def realization_mix(first, second, parents, fraction):
    """Mix two realization plans per seat and decode a single behavioural profile.

    Parents are (row, slot), with -1 for the empty sequence. Rows are in
    parent-first order. At zero mixed reach retain the first profile's row.
    """
    import numpy as np
    if not 0 <= fraction <= 1 or len(first) != len(second) or len(first) != len(parents):
        raise ValueError('invalid realization mix')
    left,right,mixed=(np.zeros_like(first) for _ in range(3))
    policy=first.copy()
    for i,(parent,action) in enumerate(parents):
        if parent >= i:
            raise ValueError('parents must precede child rows')
        a,b=(1.,1.) if parent<0 else (left[parent,action],right[parent,action])
        left[i]=a*first[i]
        right[i]=b*second[i]
        mixed[i]=(1-fraction)*left[i]+fraction*right[i]
        mass=(1-fraction)*a+fraction*b
        if mass>0:
            policy[i]=mixed[i]/mass
    return policy,mixed
