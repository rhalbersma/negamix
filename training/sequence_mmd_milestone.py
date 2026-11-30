"""Exact standard Leduc sequence-form MMD. SPDX-License-Identifier: BSL-1.0."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit
from scipy.linalg import block_diag, eig, eigh, null_space
from scipy.optimize import differential_evolution, minimize_scalar

from sequence_mmd import soft_reply
from spectral_control import coupled, mode_radius
from strategic_acceleration import GameChart, PUBLISHED
from tabular_leduc import realization


@njit
def restricted_prox(rows, dual, fixed):
    """Weight-one entropy conjugate with optional fixed conditional masses."""
    values = dual.copy()
    policy = np.zeros_like(dual)
    for row in rows:  # descendants before their own parent action
        count = np.sum(row[1:] >= 0)
        for rank in range(3):
            remaining = 1.
            known = 0.
            top = -np.inf
            for start in row[1:1+count]:
                i = start+rank
                if fixed[i] < 0:
                    top = max(top, values[i])
                else:
                    remaining -= fixed[i]
                    policy[i] = fixed[i]
                    if fixed[i] > 0:
                        known += fixed[i]*(values[i]-np.log(fixed[i]))
            total = 0.
            for start in row[1:1+count]:
                i = start+rank
                if fixed[i] < 0:
                    policy[i] = np.exp(values[i]-top)
                    total += policy[i]
            values[row[0]+rank] += known+remaining*(top+np.log(total)-np.log(remaining))
            for start in row[1:1+count]:
                i = start+rank
                if fixed[i] < 0:
                    policy[i] *= remaining/total
    return policy


@njit
def reduced_advantages(rows, gradient):
    """Conditional-on-own-parent coefficients with best-response continuations."""
    values = gradient.copy()
    gap = np.zeros_like(gradient)
    for row in rows:
        count = np.sum(row[1:] >= 0)
        for rank in range(3):
            top = -np.inf
            for start in row[1:1+count]:
                top = max(top,values[start+rank])
            for start in row[1:1+count]:
                gap[start+rank] = top-values[start+rank]
            values[row[0]+rank] += top
    return gap


def dual_mmd(policy, magnet, feedback, eta, alpha, gamma):
    new = (policy+eta*(feedback+alpha*magnet))/(1+eta*alpha)
    anchor = magnet+gamma*(new-magnet) if gamma else magnet
    return new, anchor


class SequenceGame:
    def __init__(self, chart):
        self.chart = chart
        self.matrix = chart.matrix
        self.transpose = chart.transpose
        self.rows = chart.rows
        self.split = self.matrix.shape[0]
        self.size = sum(self.matrix.shape)
        self.zeros = np.zeros(self.size)
        self.fixed = tuple(np.full(n,-1.) for n in self.matrix.shape)

    def behavior_vectors(self, p):
        result = []
        for size, (h,a,s) in zip(self.matrix.shape, self.chart.gather):
            dest = np.zeros(size)
            dest[s] = p[h,a]
            result.append(dest)
        return result

    def encode(self, p):
        policies = self.behavior_vectors(p)
        for policy in policies:
            policy[3:] = np.log(policy[3:].clip(1e-300))
        return np.concatenate(policies)

    def decode(self, dual, face=None):
        behavior = []
        plans = []
        for i, (rows, z) in enumerate(zip(self.rows, self.parts(dual))):
            if face is None:
                policy, _ = soft_reply(rows, z, self.zeros[:len(z)], 1.)
            else:
                policy = restricted_prox(rows, z, face[i])
            behavior.append(policy)
            plans.append(realization(rows, policy, len(z)))
        return tuple(behavior), tuple(plans)

    def parts(self, dual):
        return dual[:self.split], dual[self.split:]

    def gradient(self, plans):
        x,y = plans
        return np.r_[self.matrix@y, -(self.transpose@x)]

    def qre_gap(self, feedback, policies, plans, alpha):
        value = 0.
        for rows, g, p, x in zip(self.rows, self.parts(feedback), policies,plans):
            value += soft_reply(rows, g, self.zeros[:len(g)], alpha)[1]
            value += alpha*np.dot(x[3:], np.log(p[3:].clip(1e-300)))
        return max(0., float(value))

    def inactive_masks(self):
        return tuple(p.astype(bool) for p in self.behavior_vectors(self.chart.inactive))

    def support_face(self):
        return tuple(np.where(mask,p,-1.) for mask,p in
                     zip(self.inactive_masks(),self.behavior_vectors(self.chart.face)))

    def geometry(self, policies, plans, face):
        bases, inverse_roots, roots = [], [], []
        for rows, E, policy, plan, fixed in zip(self.rows,self.chart.game.E,policies,plans,face):
            equalities = [*E.toarray()]
            for row in rows:
                for start in row[1:]:
                    if start < 0:
                        break
                    for r in range(3):
                        i = start+r
                        if fixed[i] >= 0:
                            entry = np.zeros(len(plan))
                            entry[i] = 1.
                            entry[row[0]+r] = -fixed[i]
                            equalities.append(entry)
            B = null_space(np.array(equalities))
            D = []
            for row in rows:
                for start in row[1:]:
                    if start < 0:
                        break
                    for r in range(3):
                        i,parent = start+r,row[0]+r
                        D.append((B[i]-policy[i]*B[parent])/np.sqrt(plan[i]))
            D = np.asarray(D)
            values, vectors = eigh(D.T@D)
            assert values.min()>0.
            roots.append((vectors*np.sqrt(values))@vectors.T)
            inverse_roots.append((vectors/np.sqrt(values))@vectors.T)
            bases.append(B)
        W = block_diag(*[B@R for B,R in zip(bases,inverse_roots)])
        lift = block_diag(*[B@R for B,R in zip(bases,roots)])
        Bx,By = [B@R for B,R in zip(bases,inverse_roots)]
        C = Bx.T@(self.matrix@By)
        S = np.block([[np.zeros((len(C),len(C))), C],
                      [-C.T, np.zeros((C.shape[1],)*2)]])
        return S,W,lift


def spectral_record(S, floor=1e-9):
    eigs = np.linalg.eigvalsh(1j*S)
    omega = eigs[eigs>floor]
    return dict(coordinates=len(S),neutral=int(len(S)-2*len(omega)),
                slow=float(min(omega)),fast=float(max(omega)),ratio=float(max(omega)/min(omega)),
                positive_frequencies=omega.tolist())


def optimistic_jacobian(S, eta):
    I = np.eye(len(S))
    return np.block([[I+2*eta*S,-eta*S],[I,np.zeros_like(S)]])


def fit_local(J, step):
    vals,left,right = eig(J,left=True,right=True)
    idx = np.argmax(abs(vals))
    v = right[:,idx].real
    v /= np.linalg.norm(v)
    delta = v*1e-6
    linear = delta.copy()
    projected, errors = [],[]
    for _ in range(80):
        projected.append(abs(left[:,idx].conj()@delta))
        errors.append(np.linalg.norm(delta-linear))
        delta = step(delta)
        linear = J@linear
        if np.linalg.norm(linear)>1e-2:
            break
    amplitude = np.array(projected)
    use = amplitude>1e-12
    return dict(predicted=float(abs(vals[idx])),
                measured=float(np.exp(np.polyfit(np.flatnonzero(use),np.log(amplitude[use]),1)[0]))
                    if use.sum()>5 else None,
                peak_power=float(max(np.linalg.norm(np.linalg.matrix_power(J,n),2)
                                     for n in (1,2,4,8,16,32))),
                nonlinear_error=float(max(errors)),samples=len(projected))


def analyze(seq):
    clock = perf_counter()
    face = seq.support_face()
    ref = seq.encode(seq.chart.face)
    policies,plans = seq.decode(ref,face)
    S,primal,dual = seq.geometry(policies,plans,face)
    report = spectral_record(S)
    omega = np.array(report['positive_frequencies'])
    fast = omega[-1]
    def mmd_radius(v):
        eta,alpha,gamma = np.exp(v[0])/fast,np.exp(v[1])*fast,v[2]
        return float(max(mode_radius(1j*omega,eta,alpha,gamma)))
    optimum = differential_evolution(mmd_radius,[(-5,5),(-6,5),(.005,.995)],
                                    seed=42,tol=1e-7)
    optimized = np.exp(optimum.x[0])/fast,np.exp(optimum.x[1])*fast,optimum.x[2]
    def omd_radius(d):
        a = d*omega/fast
        root = np.sqrt(1.-4*a*a+0j)
        return max(np.maximum(abs(1.+2j*a+root),abs(1.+2j*a-root)))/2
    d = minimize_scalar(omd_radius,bounds=(.001,.999/np.sqrt(3)),method='bounded').x
    omd = d/fast
    projection = null_space(np.tile(np.linalg.svd(S)[2][-report['neutral']:],(1,2))) if report['neutral'] else np.eye(2*len(S))
    Q = projection
    anchor_feedback = seq.gradient(plans)
    n = len(S)
    def field(delta):
        return primal.T@(seq.gradient(seq.decode(ref+dual@delta,face)[1])-anchor_feedback)
    for name,params in (('moving-published',PUBLISHED),('moving-spectral',optimized),
                        ('optimistic',(omd,0.,0.))):
        eta,alpha,gamma = params
        J = optimistic_jacobian(S,eta) if name=='optimistic' else coupled(S,*params)
        def advance(delta):
            u,v = np.split(Q@delta,2)
            if name=='optimistic':
                return Q.T@np.r_[u+eta*(2*field(u)-field(v)),u]
            return Q.T@np.concatenate(dual_mmd(u,v,field(u),eta,alpha,gamma))
        out = fit_local(Q.T@J@Q,advance)
        out['parameters'] = params
        out['dimensionless'] = [eta*fast,alpha/fast,gamma]
        report[name] = out
    direction = np.random.default_rng(47).normal(size=n)
    direction /= np.linalg.norm(direction)
    report['jvp_error'] = float(np.max(abs((field(1e-5*direction)-field(-1e-5*direction))/2e-5-S@direction)))
    report['active_indifference'] = float(np.max(abs(primal.T@anchor_feedback)))
    gaps = np.concatenate([reduced_advantages(rows,g)[mask] for rows,g,mask in
                          zip(seq.rows,seq.parts(anchor_feedback),seq.inactive_masks())])
    report['inactive_count'] = len(gaps)
    report['near_zero_gap_count'] = int(sum(gaps<1e-7))
    report['inactive_reduced_gap_range'] = [float(gaps.min()),float(gaps.max())]
    report['affine_payoff_passes'] = 3+sum(report[k]['samples']*(2 if k=='optimistic' else 1)
                                          for k in ('moving-published','moving-spectral','optimistic'))
    report['seconds'] = perf_counter()-clock
    return report, optimized, omd


def analyze_qre(seq, maximum):
    clock = perf_counter()
    alpha = .1
    eta = alpha/maximum**2
    dual = seq.encode(seq.chart.neutral)
    for iteration in range(50001):
        policy,plans = seq.decode(dual)
        feedback = seq.gradient(plans)
        if iteration%50==0:
            gap = seq.qre_gap(feedback,policy,plans,alpha)
            # The dual residual ensures a small gap is not only cancellation.
            residual = float(np.max(abs(dual-feedback/alpha)))
            if residual<1e-10 and gap<1e-12:
                break
        dual,_ = dual_mmd(dual,seq.zeros,feedback,eta,alpha,0.)
    S,primal,lift = seq.geometry(policy,plans,seq.fixed)
    report = spectral_record(S)
    for name,step in [('fixed-paper',eta),('fixed-step-transfer',.1)]:
        c = 1/(1+step*alpha)
        def advance(delta):
            shifted = seq.gradient(seq.decode(dual+lift@delta)[1])
            return c*(delta+step*(primal.T@(shifted-feedback)))
        n = len(S)
        report[name] = fit_local(c*(np.eye(n)+step*S),advance)
    report.update(gap_chips=gap,exploit_bb=seq.chart.exploit(plans),
                  ambient_dual_residual=residual,reference_iterations=iteration,
                  reference_payoff_seat_passes=2*(iteration+1),seconds=perf_counter()-clock)
    return report


class Gate:
    def __init__(self):
        self.last_bad = -1
        self.start = self.confirm = None
        self.best = np.inf

    def observe(self, score, step, seconds):
        self.best = min(score,self.best)
        if score>1e-6:
            self.last_bad = step
            self.start = self.confirm = None
        elif step-self.last_bad>=100 and self.start is None:
            self.start = self.last_bad+1
            self.confirm = seconds


def run(seq, writer, method, params, seed, budget):
    chart = seq.chart
    is_cfr = method=='cfr+'
    is_fixed = method.startswith('fixed')
    is_omd = method=='optimistic'
    is_behavior = method.startswith('conditional')
    eta,alpha,gamma = params
    p = chart.neutral.copy()
    if seed:
        p *= np.random.default_rng(seed).uniform(.3,1.7,p.shape)
        p /= p.sum(axis=1,keepdims=True)
    if is_cfr:
        states = chart.cfr(p)
    elif is_behavior:
        u,m = chart.encode(p),chart.initial.copy()
    else:
        u = seq.encode(p)
        m = seq.zeros if is_fixed else seq.encode(chart.neutral)
    previous = None
    totals = [np.zeros(n) for n in seq.matrix.shape]
    current_gate,average_gate = Gate(),Gate()
    masks = seq.inactive_masks()
    t = payoff = prox = qre_prox = 0
    qre = inactive_p = inactive_x = anchor_p = None
    clock = perf_counter()
    while True:
        if is_cfr:
            plans = next(states)
        elif is_behavior:
            p = chart.decode(u)
            plans = chart.realization(p)
            inactive_p = float(p[chart.inactive].max())
        else:
            policies,plans = seq.decode(u)
            prox += 2
            g = seq.gradient(plans)
            payoff += 2
            inactive_p = float(max(p[mask].max() for p,mask in zip(policies,masks)))
        if not is_cfr:
            inactive_x = float(max(x[mask].max() for x,mask in zip(plans,masks)))
        current = chart.exploit(plans)
        for total,x in zip(totals,plans):
            total += (t+1)*x
        average = chart.exploit(tuple(total/((t+1)*(t+2)/2) for total in totals))
        checkpoint = t<8 or t%200==0 or perf_counter()-clock>=budget
        if checkpoint and is_fixed:
            qre = seq.qre_gap(g,policies,plans,alpha)
            qre_prox += 2
        if checkpoint and not is_cfr and not is_fixed and not is_omd:
            if is_behavior:
                anchor_p = float(chart.decode(m)[chart.inactive].max())
            else:
                magnet,_ = seq.decode(m)
                prox += 2
                anchor_p = float(max(p[mask].max() for p,mask in zip(magnet,masks)))
        elapsed = perf_counter()-clock
        if is_fixed and elapsed>=budget and not checkpoint:
            qre = seq.qre_gap(g,policies,plans,alpha)
            qre_prox += 2
            elapsed = perf_counter()-clock
        current_gate.observe(current,t,elapsed)
        average_gate.observe(average,t,elapsed)
        if checkpoint or elapsed>=budget:
            writer.writerow([method,seed,t,elapsed,current,average,qre,inactive_p,inactive_x,anchor_p,
                             payoff,prox,qre_prox,4*(t+1)])
        if elapsed>=budget:
            break
        if is_omd:
            u += eta*(g if previous is None else 2*g-previous)
            previous = g
        elif not is_cfr:
            if is_behavior:
                g = chart.gradient(p)
                payoff += 1
            u,m = dual_mmd(u,m,g,eta,alpha,gamma)
        t += 1
    return dict(method=method,seed=seed,parameters=params,seconds=elapsed,updates=t,
                final=current,best=current_gate.best,gate=current_gate.start,confirmed=current_gate.confirm,
                average=average,average_best=average_gate.best,average_gate=average_gate.start,
                average_confirmed=average_gate.confirm,regularized_gap_chips=qre,
                inactive_behavior=inactive_p,inactive_realization=inactive_x,magnet_inactive_behavior=anchor_p,
                sequence_payoff_passes=2*t if is_cfr else (0 if is_behavior else payoff),
                conditional_critic_calls=payoff if is_behavior else 0,
                prox_seat_passes=prox,qre_prox_seat_passes=qre_prox,br_seat_passes=4*(t+1)), (
                (policies,plans) if is_fixed else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('--budget',type=float,default=2.5)
    parser.add_argument('--qre-only',action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    chart = GameChart('leduc')
    chart.warmup()
    seq = SequenceGame(chart)
    ref = seq.encode(chart.face)
    behavior,plans = seq.decode(ref)
    seq.qre_gap(seq.gradient(plans),behavior,plans,.1)
    restricted_prox(seq.rows[0],ref[:seq.split],seq.support_face()[0])
    maximum = np.max(abs(seq.matrix.data))
    if args.qre_only:
        report = analyze_qre(seq,maximum)
        (args.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
        return
    spectral,tuned,omd = analyze(seq)
    trials = {'cfr+':(0.,0.,0.),'conditional-published':PUBLISHED,'conditional-spectral':chart.params,
              'fixed-paper':(.1/maximum**2,.1,0.),'fixed-step-transfer':(.1,.1,0.),
              'moving-published':PUBLISHED,'moving-spectral':tuned,'optimistic':(omd,0.,0.)}
    runs = []
    fixed_solution = None
    with gzip.open(args.output/'curves.csv.gz','wt',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['method','seed','step','seconds','exploit_bb','average_bb','qre_gap_chips',
                         'max_inactive_behavior','max_inactive_realization','max_magnet_inactive_behavior',
                         'payoff_passes','prox_seat_passes','qre_prox_seat_passes','br_seat_passes'])
        for method,params in trials.items():
            for seed in (0,42,7):
                trial,qre = run(seq,writer,method,params,seed,args.budget)
                if method=='fixed-paper' and seed==0:
                    fixed_solution = qre
                runs.append(trial)
            print(method,[(r['best'],r['final'],r['average'],r['regularized_gap_chips'])
                          for r in runs[-3:]],flush=True)
    S,_,_ = seq.geometry(*fixed_solution,seq.fixed)
    qre_data = spectral_record(S)
    for name in ('fixed-paper','fixed-step-transfer'):
        eta,alpha,_ = trials[name]
        qre_data[name] = float(max(np.sqrt(1+(eta*np.array(qre_data['positive_frequencies']))**2))
                               /(1+eta*alpha))
    conditional = json.loads((Path(__file__).resolve().parents[1]/
                              'results/standard-leduc-spectral/summary.json').read_text())
    report = dict(sequence_nash=spectral,sequence_qre=qre_data,
                  conditional_nash=dict(ratio=conditional['fast_frequency']/conditional['slow_frequency'],
                                        local=conditional['local']),
                  matrix_max_entry=float(maximum),budget_seconds=args.budget,runs=runs)
    (args.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
