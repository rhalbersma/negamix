# SPDX-License-Identifier: BSL-1.0
"""Evidence-driven G0–S0 orchestration without a substitute native search engine."""
import argparse
from contextlib import contextmanager
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from calibration_state import (CONTEXTS, GAMES, LABELS, SEEDS, STAGES, START, WINDOW,
                               check_catalog_record, component, dependencies, digest,
                               identifier, load, paired_gate, verified, write)

ROOT = Path(__file__).resolve().parents[1]
MATRIX = set(GAMES[:3])
NEURAL_FILES = tuple(f'training/{name}.py' for name in (
    'calibrate','calibration_state','calibration_neural','nnue_capacity_ladder','nnue_loop',
    'nnue_sog_matrix','nnue_sog_loss','negamix_nnue','logspace','perturbation','closed_loop_cfr',
    'closed_loop_graph','cfr_optimizer','generic_neural_tree'))
S8_REF = '78c19ed08e9e5faee0ca6f3327a6c627feba3941'


def cell(status, reason, **data):
    return dict(status=status, reason=reason, **data)


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise ValueError(f'game already locked: {path}') from exc
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(str(os.getpid()))
        yield
    finally:
        path.unlink()


def verify_certificate(path, storage, identity, contexts, target):
    if not path.exists():
        return None
    record = load(path)
    if record.get('status') != 'Certified' or record.get('identity') != identity:
        return None
    try:
        traces = {int(seed):load(verified(storage, data['window_artifact']))
                  for seed, data in record['seeds'].items()}
        for data in record['seeds'].values():
            verified(storage, data['artifact'])
    except (ValueError, KeyError) as exc:
        raise ValueError(f'invalid neural certificate: {exc}') from exc
    if not paired_gate(traces, contexts, target)['passed']:
        raise ValueError('archived window no longer validates')
    return record


def warm_inputs(args, game, cfg):
    if not args.warm_root:
        return {}
    manifest = args.warm_root/'manifest.json'
    if not manifest.exists():
        raise ValueError('warm checkpoint directory lacks its archive manifest')
    entry = load(manifest).get(game)
    if not entry or entry['recipe'] != [*cfg['width'], cfg['formulation'], cfg['arm']]:
        return {}
    if entry['revision'] != '10eac0a71030521668000b6a08fa6c85b6a7c641':
        raise ValueError('unexpected warm checkpoint provenance')
    return {seed: verified(args.warm_root, data)
            for seed, data in entry['checkpoints'].items()}


def frozen_retreat(args, cfg, stage, directory, teacher, failures, contexts, target, key):
    from calibration_neural import run_seed

    reviews = {}
    if stage == 'A' or args.retreat_fits == 0:
        return reviews
    for seed, outcome in failures.items():
        if outcome['gate']['passed']:
            continue
        model = verified(args.output, outcome['artifact'])
        identity = dict(stage=stage, seed=seed, failure=outcome['artifact']['sha256'], parent=key)
        replay, records = run_seed(cfg, stage, int(seed), directory/'retreat'/seed, args.output, teacher,
                                   model, contexts, target, WINDOW, args.retreat_fits, identity, retreat=True)
        reviews[seed] = dict(replay=replay,
                             diagnosis=('frozen target passes; examine moving teacher or feedback'
                                        if replay['gate']['passed'] else
                                        'fixed-target fit remains above gate; extend fitting before widening'))
    return reviews


def certify_rung(args, cfg, stage, directory, prior, teacher, target, contexts, upstream):
    from calibration_neural import run_seed

    key = dict(config=cfg, stage=stage, parent=upstream, threshold=target, window=WINDOW)
    path = directory/'certificate.json'
    cached = verify_certificate(path, args.output, key, contexts, target)
    if cached:
        return cached
    directory.mkdir(parents=True, exist_ok=True)
    write(directory/'status.json',cell('Running','evaluating paired 32-fit windows',identity=key))
    timing = time.perf_counter()
    results, logs = {}, {}
    runtime = dict(cfg, teacher_root=str(args.teacher_root))
    horizons = sorted({min(args.max_fits, limit) for limit in
                       [32 * 2**k for k in range(args.max_fits.bit_length())]})
    for limit in horizons:
        for seed in SEEDS:
            label = str(seed)
            parent = prior.get(label)
            seed_id = dict(rung=key, seed=seed, input=component(parent,args.teacher_root)
                           if parent and parent.is_relative_to(args.teacher_root) else
                           {'sha256': digest(parent)} if parent else None)
            results[label],logs[seed] = run_seed(runtime,stage,seed,directory/label,args.output,
                                                teacher,parent,contexts,target,WINDOW,limit,seed_id)
        gate = paired_gate(logs, contexts, target)
        if gate['passed']:
            break
    for seed, result in results.items():
        window_path = directory/seed/'window.json'
        write(window_path, logs[int(seed)][-WINDOW:])
        result['window_artifact'] = component(window_path, args.output)
        result['context'] = list(contexts)
        result['work'] = {k: logs[int(seed)][-1].get(k) for k in
                          ('adam_steps','proposal_adam_steps','rounds','fit_seconds','training_passes',
                           'parameters','dense_macs','cpu_single_state_thread_ns','weight_bytes')}
    data = dict(identity=key,seeds=results,wall_seconds=time.perf_counter()-timing,
                backend='PyTorch FP64 with Numba materialized PDCFR+',
                fit_budget=args.max_fits,certification_window=WINDOW)
    if gate['passed']:
        output = cell('Certified','both seeds and all applicable contexts passed',**data)
        write(path,output)
    else:
        def peak(group):
            return max(row[k] for row in group for k in contexts)
        stalled = any(len(group)>=2*WINDOW and
                      peak(group[-WINDOW:]) >= .9*peak(group[-2*WINDOW:-WINDOW])
                      and not results[str(seed)]['gate']['passed'] for seed,group in logs.items())
        replay = frozen_retreat(args,cfg,stage,directory,teacher,results,contexts,target,key) if stalled else {}
        output = cell('Failed gate', 'stalled at bounded work' if stalled else 'window misses gate at work cap',
                      stalled=stalled,retreat=replay,**data)
    write(directory/'status.json',output)
    return output


def search_stage(args, game, certificate, target):
    if game in MATRIX:
        return cell('Not applicable','certified single-stage simultaneous game has no continuation frontier',
                    validated_degenerate=True, parent=identifier(certificate))
    if not args.s0_driver:
        return cell('Blocked','S8 native export/search adapter and certified evaluation are required',
                    s8_revision=S8_REF,parent=identifier(certificate))
    plan = args.output/game/'s0-plan.json'
    request = dict(game=game, parent=identifier(certificate), target=target, s8_revision=S8_REF,
                   workspace=str(args.output), seats=2, seeds=SEEDS, window=WINDOW,
                   checkpoints={seed: data['artifact'] for seed,data in certificate['seeds'].items()})
    report = plan.with_name('s0-'+identifier(request)[:16]+'.json')
    write(plan,request)
    if not report.exists():
        subprocess.run([sys.executable,str(args.s0_driver),str(plan),str(report)],
                       check=True,timeout=args.s0_timeout)
    result = load(report)
    for check_key,value in [('request_id', identifier(request)),('engine_revision',S8_REF),
                            ('backend','native-c++'),('range_mode','explicit')]:
        if result.get(check_key) != value:
            return cell('Blocked',f'native report has incompatible {check_key}')
    if result.get('optimizer') not in ('rm+','pdcfr+'):
        return cell('Blocked','selected growing-tree optimizer has no validated adapter')
    parity = result.get('parity',{})
    if any(not isinstance(parity.get(k),(float,int)) or not 0 <= parity[k] <= 1e-8
           for k in ('policy_max_abs','value_max_abs','incremental_accumulator_max_abs')):
        return cell('Failed gate','native incremental inference parity is incomplete')
    budget = result.get('move_budget_ns',0)
    if not isinstance(budget,(float,int)) or not math.isfinite(budget) or budget <= 0:
        return cell('Blocked','native report lacks a finite move budget')
    trials = {int(seed): group for seed,group in result['trials'].items()}
    review = paired_gate(trials,('exact_deployed',),target)
    work = ('move_ns','public_expansions','private_histories','regret_updates','nnue_evaluations',
            'peak_bytes','persistent_bytes','interventions')
    if set(trials) != set(SEEDS) or not all(
            group and all(isinstance(row.get(k),(float,int)) and math.isfinite(row[k]) and row[k] >= 0
                          for k in work) and row['move_ns'] <= budget
            for group in trials.values() for row in group[-WINDOW:]):
        return cell('Failed gate','native work or move budget is incomplete',gate=review)
    return cell('Certified' if review['passed'] else 'Failed gate','native deployed policy gate',
                gate=review, artifact=component(report,args.output),parent=identifier(certificate))


def game_pipeline(args, game, catalog, execute):
    records = catalog['games'][game]
    g0 = check_catalog_record(records['G0'],ROOT,args.evidence)
    g1 = (check_catalog_record(records['G1'],ROOT,args.evidence,g0) if g0['status']=='Certified'
          else cell('Blocked','requires G0'))
    result = dict(G0=g0,G1=g1)
    if g1['status'] != 'Certified':
        return dict(result, **{s:cell('Blocked','requires G1') for s in STAGES[2:]})
    if game == 'mia':
        return dict(result,A=cell('Failed gate','G2 direct deployment remains above the 1 mBB gate',pr=97),
                    **{s:cell('Blocked','requires Mia G2 and Phase A certification') for s in STAGES[3:]})
    if args.optimizer != 'pdcfr+':
        return dict(result, **{s:cell('Blocked','native B/BH matched neural adapter is not yet certified',
                                      optimizer=args.optimizer,shadow_only=True) for s in STAGES[2:]})
    acc, hidden, form, arm = START[game]
    if args.width:
        acc,hidden = args.width
    form,arm = args.formulation or form, args.arm or arm
    cfg = dict(game=game,width=[acc,hidden],formulation=form,arm=arm,optimizer=args.optimizer,
               dependencies=dependencies(ROOT,NEURAL_FILES))
    reference = load(verified(args.evidence,g1['artifacts'][0]))
    target = reference['units_per_milli']*args.target_milli
    if max(reference['teacher_exploitability'],g1['average']) >= target:
        return dict(result, **{s:cell('Blocked','selected G1 reference misses the stricter requested threshold')
                               for s in STAGES[2:]})
    cfg['teacher'] = reference['teacher']
    teacher = verified(args.teacher_root,cfg['teacher']) if execute and args.through not in ('G0','G1') else None
    contexts = ('autonomous_own',) if arm == 'sog-pv' else CONTEXTS
    upstream = identifier(g1)
    provisional = game in ('pennies','rps','perturbed','kuhn','kuhn13')
    found = False
    for attempt in range(args.max_models):
        directory = args.output/game/identifier(cfg)[:16]
        prior = warm_inputs(args,game,cfg) if execute else {}
        for stage in 'ABCDE':
            if stage != 'A' and result[chr(ord(stage)-1)]['status'] != 'Certified':
                result[stage]=cell('Blocked',f'requires {chr(ord(stage)-1)} on both seeds')
                continue
            key = dict(config=cfg,stage=stage,parent=upstream,threshold=target,window=WINDOW)
            path = directory/stage/'certificate.json'
            record = verify_certificate(path,args.output,key,contexts,target)
            if not record and execute and STAGES.index(stage) <= STAGES.index(args.through):
                record = certify_rung(args,cfg,stage,directory/stage,prior,teacher,target,contexts,upstream)
            if not record:
                status = path.with_name('status.json')
                saved = load(status) if status.exists() else {}
                if saved and saved.get('identity') == key and saved['status'] != 'Certified':
                    record = saved
                elif provisional:
                    record = cell('Provisional pass','PR #104 used a four-fit window',pr=104)
                else:
                    record = cell('Failed gate','archived Phase A candidate above target',pr=104)
            result[stage] = record
            if record['status'] == 'Certified':
                upstream = identifier(record)
                prior = {seed:verified(args.output, data['artifact']) for seed,data in record['seeds'].items()}
        if (result['A'].get('stalled') and not args.width and attempt+1 < args.max_models):
            # Frozen fits failed to improve at the bounded work horizon. Change one dimension only.
            cfg = dict(cfg,width=[cfg['width'][0],cfg['width'][1]*2])
            upstream = identifier(g1)
            continue
        found = result['E']['status'] == 'Certified'
        break
    if not found:
        result['S0'] = cell('Blocked','requires E on both seeds')
    elif game in MATRIX or (execute and args.through == 'S0'):
        result['S0'] = search_stage(args,game,result['E'],target)
    else:
        result['S0'] = cell('Blocked','native S8 evaluation has not run',s8_revision=S8_REF)
    return result


def dashboard(args, catalog, updated):
    rows = {}
    for game in GAMES:
        try:
            rows[game] = updated.get(game) or game_pipeline(args,game,catalog,False)
        except (ValueError, KeyError) as exc:
            rows[game] = {stage:cell('Blocked',str(exc)) for stage in STAGES}
    write(args.output/'matrix.json',dict(schema=1,games=rows))
    lines = ['# G0–S0 calibration dashboard','','| Game | '+' | '.join(STAGES)+' |',
             '| --- |'+' --- |'*len(STAGES)]
    for game,row in rows.items():
        lines.append('| '+LABELS[game]+' | '+' | '.join(row[s]['status'] for s in STAGES)+' |')
    lines += ['', '## Open gates', '']
    for game,row in rows.items():
        for stage in STAGES:
            r = row[stage]
            if r['status'] in ('Failed gate','Provisional pass') or (stage == 'S0' and r['status']=='Blocked'):
                lines.append(f"- {LABELS[game]} {stage} — {r['reason']}.")
    (args.output/'matrix.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', nargs='+', default=['all'], choices=(*GAMES,'leduc','all'))
    parser.add_argument('--through',choices=STAGES,default='S0')
    parser.add_argument('--seeds',type=int,nargs=2,default=list(SEEDS))
    parser.add_argument('--target-milli',type=float,default=1.)
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--teacher-root',type=Path,required=True)
    parser.add_argument('--warm-root',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--plan',action='store_true',help='verify evidence and render the dashboard without training')
    parser.add_argument('--max-fits',type=int,default=128,help='per-stage additional fits per seed')
    parser.add_argument('--max-models',type=int,default=2,help='maximum independently trained candidate widths')
    parser.add_argument('--retreat-fits',type=int,default=32)
    parser.add_argument('--width',type=int,nargs=2,metavar=('ACCUMULATOR','HIDDEN'))
    parser.add_argument('--formulation',choices=('negamix','sum-only','cfv-only','sog'))
    parser.add_argument('--arm',choices=('policy','equal','sog-inspired','policy10','sog-pv','sog-pv-unsupervised'))
    parser.add_argument('--optimizer',choices=('pdcfr+','b','bh'),default='pdcfr+')
    parser.add_argument('--s0-driver',type=Path,help='existing S8 integration accepting PLAN RESULT arguments')
    parser.add_argument('--s0-timeout',type=int,default=600)
    args = parser.parse_args()
    if sorted(args.seeds) != list(SEEDS):
        parser.error('certification requires seeds 0 and 42')
    if not 0 < args.target_milli <= 1 or args.max_fits < WINDOW or not 1 <= args.max_models <= 3:
        parser.error('target must be in (0, 1], at least 32 fits are required, and max-models is 1–3')
    if args.retreat_fits and args.retreat_fits < WINDOW:
        parser.error('retreat independently requires a full 32-fit window')
    if args.width and min(args.width) <= 0:
        parser.error('widths must be positive')
    args.output = args.output.resolve()
    args.teacher_root = args.teacher_root.resolve()
    args.evidence = args.evidence.resolve()
    if args.warm_root:
        args.warm_root = args.warm_root.resolve()
    if args.s0_driver:
        args.s0_driver = args.s0_driver.resolve()
    catalog = load(args.evidence/'catalog.json')
    if catalog.get('schema') != 1 or set(catalog['games']) != set(GAMES):
        parser.error('calibration catalog has an unsupported schema or missing games')
    games = GAMES if 'all' in args.game else tuple(dict.fromkeys('lp3' if g=='leduc' else g for g in args.game))
    updated = {}
    if args.plan:
        dashboard(args,catalog,{})
        return
    for game in games:
        try:
            if not args.resume and (args.output/game).exists():
                raise ValueError('existing game state requires --resume')
            with lock(args.output/game/'lock'):
                updated[game] = game_pipeline(args,game,catalog,True)
        except (ValueError, KeyError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
            print(game, str(exc), file=sys.stderr,flush=True)
            existing = game_pipeline(args,game,catalog,False)
            for s in STAGES[2:]:
                if existing[s]['status'] != 'Certified':
                    existing[s] = cell('Blocked',str(exc))
            updated[game] = existing
    dashboard(args,catalog,updated)


if __name__ == '__main__':
    main()
