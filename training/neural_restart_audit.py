"""Recover the width-64 capped Leduc baseline. SPDX-License-Identifier: BSL-1.0."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter

import numba
import numpy as np
import scipy
import torch

from neural_only import A, Game, chance, instant_policy
from neural_wide import Net
from sequence_mmd import behavior_from_plan
from tabular_leduc import best_response, cfr_step, realization, sequence_arrays, uniform


MICRO_BB_PER_CHIP_SUM = 250_000.


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def evaluate(game, rows, plans):
    x, y = plans
    a = game.matrix
    left, right = a @ y, -(a.T @ x)
    native = (game.br(left, 0)[0], game.br(right, 1)[0])
    compiled = (best_response(rows[0], left.copy()), best_response(rows[1], right.copy()))
    np.testing.assert_allclose(compiled, native, atol=1e-12, rtol=0)
    return sum(compiled)*MICRO_BB_PER_CHIP_SUM


def restore_checkpoint(game, rows, directory):
    checkpoint = directory/'resume.pt'
    # The legacy state includes pickled NumPy replay arrays. Load trusted runs only.
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = state['config']
    if config['width'] != 64:
        raise ValueError('expected the archived width-64 model')
    epoch = state['epoch']
    model = Net(64).eval()
    model.load_state_dict(state['model'], strict=True)
    magnet = Net(64)
    magnet.load_state_dict(state['magnet'], strict=True)
    rng = np.random.default_rng()
    rng.bit_generator.state = state['rng']
    policy_file = directory/f'epoch_{epoch}.pt'
    historical = torch.load(policy_file, map_location='cpu', weights_only=True)
    if not all(torch.equal(t, historical[name]) for name, t in model.state_dict().items()):
        raise ValueError('resume policy and evaluated snapshot differ')
    if config['parameters'] != sum(p.numel() for p in model.parameters()):
        raise ValueError('checkpoint parameter count mismatch')
    start = perf_counter()
    p, ranges, _, _, _, _ = game.policy(model)
    plans = game.realization(p)
    score = evaluate(game, rows, plans)
    league = directory/f'league_{epoch}.npz'
    with np.load(league) as saved:
        for x, k in zip(plans, ('x', 'y')):
            np.testing.assert_allclose(x, saved[k], atol=1e-10, rtol=1e-5)
    logs = json.loads((directory/'results.json').read_text())
    recorded = logs[epoch]['ivey']*1000
    np.testing.assert_allclose(score, recorded, atol=.01, rtol=0)
    chosen = np.unique(np.r_[game.ids[0], game.ids[::100], game.ids[-1]])
    one_forward_error = 0.
    for h in chosen:
        point, _, _ = instant_policy(model, game.s[h], ranges[h], len(game.ch[h]))
        one_forward_error = max(one_forward_error, float(np.max(abs(point-p[h]))))
    if one_forward_error > 1e-6:
        raise ValueError('single-history inference diverges from exact enumeration')
    return dict(epoch=epoch, config=config, state_keys=sorted(state),
                replay_epochs=len(state['buffer']), exploit_micro_bb=score,
                saved_exploit_micro_bb=recorded,
                saved_nash_reference_loss_milli_bb=logs[epoch]['nash_loss'],
                inference_histories_checked=len(chosen), forward_max_abs_error=one_forward_error,
                replay_archive=dict(resume_bytes=checkpoint.stat().st_size,
                                    resume_sha256=digest(checkpoint),
                                    model_sha256=digest(policy_file),
                                    realization_sha256=digest(league)),
                evaluation_seconds=perf_counter()-start)



def check_policy_floor(game, rows, plans):
    """Diagnostic using the external equilibrium with the historical readout floor."""
    policy = np.zeros((game.N,3,A))
    for seat, (seq_rows, x) in enumerate(zip(rows,plans)):
        behavior = behavior_from_plan(seq_rows, x)
        for _, starts, h in game.groups[seat]:
            for a, start in enumerate(starts):
                policy[h,:,a] = behavior[start:start+3]
    scores = {}
    for probability in (0.,1e-7,1e-6,1e-5):
        perturbed = policy.copy()
        for h in game.ids:
            count = len(game.ch[h])
            perturbed[h,:,:count] = (1-probability)*policy[h,:,:count]+probability/count
        scores[str(probability)] = evaluate(game,rows,game.realization(perturbed))
    return scores


def cfr_reference(game, rows, iterations, report_every, output, initial_regret_bb=0.):
    size = game.seq
    policies = [uniform(r, n) for r,n in zip(rows,size)]
    regrets = [np.zeros(n) for n in size]
    for regret in regrets:
        regret[3:] = 2*initial_regret_bb  # cfr_step consumes native chip units.
    totals = [np.zeros(n) for n in size]
    a = game.matrix
    at = a.T.tocsr()
    # Compile on copies so setup leaves the cold start untouched.
    for r,p,s in zip(rows,policies,size):
        realization(r, p, s)
        cfr_step(r, p, np.zeros(s), np.zeros(s))
        best_response(r, np.zeros(s))
    training = evaluation = 0.
    checkpoint_count = current_streak = average_streak = 0
    current_gate = average_gate = None
    writer = csv.writer(output,lineterminator='\n')
    writer.writerow(['update','seat_traversals','training_seconds','evaluation_seconds',
                     'current_micro_bb','average_micro_bb','current_streak','average_streak'])
    for step in range(iterations+1):
        clock = perf_counter()
        x,y = [realization(r,p,n) for r,p,n in zip(rows,policies,size)]
        for total,plan in zip(totals,(x,y)):
            total += (step+1)*plan
        training += perf_counter()-clock
        if step%report_every==0 or step==iterations:
            clock = perf_counter()
            mass = (step+1)*(step+2)/2
            current = (best_response(rows[0],a@y)+best_response(rows[1],-(at@x)))*MICRO_BB_PER_CHIP_SUM
            average = (best_response(rows[0],a@(totals[1]/mass))+
                       best_response(rows[1],-(at@(totals[0]/mass))))*MICRO_BB_PER_CHIP_SUM
            checkpoint_count += 1
            evaluation += perf_counter()-clock
            current_streak = current_streak+1 if current<1. else 0
            average_streak = average_streak+1 if average<1. else 0
            if current_streak==100 and current_gate is None:
                current_gate = step
            if average_streak==100 and average_gate is None:
                average_gate = step
            writer.writerow([step,2*step,training,evaluation,current,average,current_streak,average_streak])
        if step==iterations or average_streak==100:
            break
        clock = perf_counter()
        policies[0] = cfr_step(rows[0],policies[0],regrets[0],a@y)
        x = realization(rows[0],policies[0],size[0])
        policies[1] = cfr_step(rows[1],policies[1],regrets[1],-(at@x))
        training += perf_counter()-clock
    return dict(final_current_micro_bb=current,final_average_micro_bb=average,
                current_confirmed_at=current_gate,average_confirmed_at=average_gate,
                final_current_streak=current_streak,final_average_streak=average_streak,
                steps=step,max_steps=iterations,report_every=report_every,checkpoints=checkpoint_count,
                initial_regret_bb=initial_regret_bb,
                training_seconds=training,evaluation_seconds=evaluation,
                evaluation_br_seat_passes=4*checkpoint_count,
                persistent_strategy_bytes=sum(x.nbytes for x in (*policies,*regrets,*totals)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--baseline-only',action='store_true')
    parser.add_argument('--iterations',type=int,default=200000,
                        help='maximum updates, stopping at the confirmed average gate')
    parser.add_argument('--report-every',type=int,default=100)
    parser.add_argument('--curves',required=True,type=Path)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--initial-regret-bb',type=float,default=0.)
    args = parser.parse_args()
    if args.iterations<0 or args.report_every<=0 or args.threads<=0:
        parser.error('invalid iteration, cadence or thread count')
    if not args.baseline_only and args.archive is None:
        parser.error('--archive is required for the checkpoint audit')
    clock = perf_counter()
    torch.set_num_threads(args.threads)
    game = Game(16)
    np.testing.assert_allclose(chance(-1).sum(),1.,atol=1e-15)
    np.testing.assert_allclose(sum(chance(rank) for rank in range(3)),
                               chance(-1),atol=1e-15)
    rows = [sequence_arrays(group) for group in game.groups]
    if args.baseline_only:
        with args.curves.open('x',newline='') as f:
            baseline = cfr_reference(game,rows,args.iterations,args.report_every,f,args.initial_regret_bb)
        baseline['whole_seconds'] = perf_counter()-clock
        print(json.dumps(baseline,separators=(',',':')))
        return
    model = restore_checkpoint(game,rows,args.archive)
    with np.load(args.archive/'nash_16.npz') as saved:
        nash = saved['x'],saved['y']
    equilibrium = evaluate(game,rows,nash)
    if abs(equilibrium)>1.:
        raise ValueError('external reference fails exact BR validation')
    floor = check_policy_floor(game,rows,nash)
    with args.curves.open('x',newline='') as f:
        baseline = cfr_reference(game,rows,args.iterations,args.report_every,f,args.initial_regret_bb)
    print(json.dumps(dict(
        software=dict(python=platform.python_version(),numpy=np.__version__,
                      torch=torch.__version__,scipy=scipy.__version__,numba=numba.__version__,
                      torch_threads=args.threads,cuda_available=torch.cuda.is_available()),
        game=dict(stack_chips=game.stack,ante_chips=1,chips_per_bb=2,max_bets=4,
                  nodes=game.N,decision_histories=len(game.ids),
                  sequences=game.seq,root_actions=len(game.ch[0])),
        archive=model,reference=dict(value_chips=float(nash[0]@(game.matrix@nash[1])),
                                     exploit_micro_bb=equilibrium,
                                     floor_diagnostic_micro_bb=floor),baseline=baseline),
        separators=(',',':')))


if __name__=='__main__':
    main()
