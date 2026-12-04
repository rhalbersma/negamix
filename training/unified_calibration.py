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
    if any(not math.isfinite(r['scores'].get(k,float('nan'))) or not 0 <= r['scores'][k] < threshold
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


@dataclass(frozen=True)
class ContextContract:
    version: str
    required: tuple

    def __post_init__(self):
        if not self.version or len(self.required)!=len(PHASES) or any(
                not r or len(set(r))!=len(r) or not set(r)<=set(CONTEXTS) for r in self.required):
            raise ValueError('invalid phase context contract')

    def at(self, phase):
        required=self.required[PHASES.index(phase)]
        return dict(required=list(required),diagnostic=[k for k in CONTEXTS if k not in required])

    def identity(self):
        return dict(version=self.version,phases={p:self.at(p) for p in PHASES})


ALL_CONTEXTS = ContextContract('all-contexts-v1',(CONTEXTS,)*5)
# Historical LP13 qualification, for reading/reference only. This does not
# overwrite a certificate or select an LP13 recipe in the training harness.
LP13_QUALIFICATION = ContextContract('lp13-bc-explicit-reference-v1',
    ((CONTEXTS[1],),CONTEXTS[:2],CONTEXTS[:2],CONTEXTS,CONTEXTS))


def budget_progress(rows, config):
    return len(rows)==config.max_fits and all(row['accepted'] for row in rows)


def calibrate(adapter_factory, output, identity, threshold, evaluate=None, config=Config(), through='E',
              *, contract=ALL_CONTEXTS, progress=budget_progress, progress_version='fixed-budget-v1'):
    """Train without consulting the optional external observer.

    Progress receives only training telemetry. Scores are computed on isolated
    restored adapters after a phase's training ends, for evidence only.
    """
    if not math.isfinite(threshold) or threshold<=0 or through not in PHASES:
        raise ValueError('invalid calibration gate')
    if config.adam_steps!=128 or config.max_fits<32:
        raise ValueError('certification requires 128 Adam steps and 32 consecutive fits')
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    file=output/'journal.json'
    key=dict(adapter=identity,config=asdict(config),threshold=threshold,
             contexts=contract.identity(),progress=progress_version)
    journal=json.loads(file.read_text()) if file.exists() else {'identity':key,'phases':{}}
    if journal['identity']!=key:
        raise ValueError('resume identity mismatch')
    adapters={}
    for seed in (0,42):
        adapter=adapters[seed]=adapter_factory(seed,config)
        for previous in reversed(list(journal['phases'].values())):
            rows=previous['seeds'].get(str(seed),[])
            if rows:
                checkpoint=output/rows[-1]['checkpoint']
                if digest(checkpoint)!=rows[-1]['sha256']:
                    raise ValueError('checkpoint checksum mismatch')
                adapter.restore(checkpoint)
                break
    for phase in PHASES:
        record=journal['phases'].setdefault(phase,{'progress':'Running','seeds':{}})
        if record['progress']=='Running':
            ready={}
            for seed,adapter in adapters.items():
                rows=record['seeds'].setdefault(str(seed),[])
                if not rows:
                    adapter.enter(phase)
                for fit in range(len(rows)+1,config.max_fits+1):
                    if (rows and not rows[-1]['accepted']) or progress(rows,config):
                        break
                    metrics=adapter.fit()
                    name=f'{phase}-{seed}-{fit:04}.pt.gz'
                    adapter.save(output/name)
                    rows.append(dict(fit=fit,checkpoint=name,sha256=digest(output/name),**metrics))
                    write(file,journal)
                ready[str(seed)]=progress(rows,config)
            record['progress']='Ready' if all(ready.values()) else 'Stopped'
            write(file,journal)
        if record['progress']!='Ready' or phase==through:
            break
    # Training on all eligible phases has ended. Nothing on the optimizer or
    # progression path reads this independently replaceable sidecar.
    evidence={}
    for phase,record in journal['phases'].items():
        evidence[phase]={'status':'Unassessed','contexts':contract.at(phase),'seeds':{}}
        if evaluate is None:
            continue
        required=contract.at(phase)['required']
        gates={}
        for seed,rows in record['seeds'].items():
            observer=adapter_factory(int(seed),config)
            scored=[]
            for row in rows:
                checkpoint=output/row['checkpoint']
                if digest(checkpoint)!=row['sha256']:
                    raise ValueError('observer checkpoint checksum mismatch')
                observer.restore(checkpoint)
                scored.append(dict(row,scores=evaluate(observer)))
            windows=[streak(scored[:i],required,threshold,config.adam_steps)
                     for i in range(32,len(scored)+1)]
            gates[seed]=windows[-1] if windows else None
            first=next((w for w in windows if w),None)
            evidence[phase]['seeds'][seed]={
                'window':gates[seed], 'historical_first_window':first,
                'historical_first_checkpoint':rows[first['last']-1]['checkpoint'] if first else None,
                'scores':[r['scores'] for r in scored]}
        evidence[phase]['status']='Certified' if set(gates)=={'0','42'} and all(gates.values()) else 'Failed gate'
    write(output/'certification.json',evidence)
    return dict(journal,certification=evidence)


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


def classify_merit(before, after):
    """Distinguish a measured regression from a binary64-scale change.

    Unit-scaled envelope is a diagnostic convention for summed/reduced
    nonnegative losses. It is not a certified forward error bound.
    """
    if not math.isfinite(before) or not math.isfinite(after):
        return 'nonfinite'
    envelope=32*math.ulp(max(1.,abs(before),abs(after)))
    delta=after-before
    if abs(delta)<=envelope:
        return 'precision-scale'
    return 'decreased' if delta<0 else 'increased'


def transition_supervision(first, second, parents, fraction, contexts):
    """One decoded plan, reused verbatim as the target in every context."""
    plan, realization=realization_mix(first,second,parents,fraction)
    return {k:plan.copy() for k in contexts}, realization.sum(axis=1)


def transition_policy_loss(predictions, targets, own_mass):
    """Own-realization weighted forward cross entropy for a shared plan.

    Predictions come from distinct context forwards. Only positive joint
    weight contributes. Callers must mask illegal actions before prediction.
    """
    import numpy as np
    if set(predictions)!=set(targets):
        raise ValueError('prediction contexts do not match transition targets')
    denominator=float(own_mass.sum())
    if not denominator:
        raise ValueError('no supported realization rows')
    result={}
    for ctx,target in targets.items():
        joint=target*own_mass[:,None]
        mask=joint>0
        pred=predictions[ctx][mask]
        result[ctx]=float('inf') if np.any(pred<=0) else -float(joint[mask]@np.log(pred))/denominator
    return result
