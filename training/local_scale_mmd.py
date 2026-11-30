"""Dimensionless conditional-Q MMD. SPDX-License-Identifier: BSL-1.0."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from time import perf_counter

from numba import njit
import numpy as np
from scipy.linalg import helmert
from scipy.optimize import differential_evolution

from kuhn_ladder import DEALS, NEXT, OWNERS, tree
from neural_only import chance
from sequence_mmd_milestone import Gate
from spectral_control import coupled, mode_radius
from strategic_acceleration import GameChart
from tabular_leduc import best_response, critic

METHODS = ('range', 'rms', 'adagrad', 'probe1', 'probe4')
COMMON = ((.10,.10,.05), (.35,.15,.20))
BETA = .95
EPSILON = .05
PERIOD = 64
DELTA = 1e-4


@njit
def frame_decode(z, basis, support, fixed):
    out = fixed.copy()
    for i in range(len(support)):
        values = basis[i] @ z[i]
        maximum = -np.inf
        mass = 1.
        for a in range(support.shape[1]):
            if support[i,a]:
                maximum = max(maximum,values[a])
            else:
                mass -= fixed[i,a]
        total = 0.
        for a in range(support.shape[1]):
            if support[i,a]:
                out[i,a] = np.exp(values[a]-maximum)
                total += out[i,a]
        for a in range(support.shape[1]):
            if support[i,a]:
                out[i,a] *= mass/total
    return out


class Frame:
    """One orthonormal zero-sum chart per nonempty supported simplex."""
    def __init__(self, support, fixed):
        self.support = support.copy()
        self.fixed = np.where(support,0.,fixed)
        n,a = support.shape
        self.dims = support.sum(axis=1)-1
        self.basis = np.zeros((n,a,a-1))
        for i,k in enumerate(self.dims):
            if k:
                self.basis[i,support[i],:k] = helmert(k+1).T
        self.valid = np.arange(a-1)[None,:]<self.dims[:,None]
        self.rows = np.repeat(np.arange(n),self.dims)
        self.counts = np.maximum(self.dims+1,1)

    def project(self, actions):
        # Subtract a common value before applying the basis, so an
        # exactly constant action vector has an exactly zero force.
        return np.einsum('ijk,ij->ik',self.basis,actions-actions[:,:1])[self.valid]

    def encode(self, policy):
        return self.project(np.log(policy.clip(1e-300)))

    def decode(self, z):
        padded = np.zeros(self.valid.shape)
        padded[self.valid] = z
        return frame_decode(padded,self.basis,self.support,self.fixed)

    def row_sum(self, coordinate_values):
        return np.bincount(self.rows,weights=coordinate_values,minlength=len(self.dims))

    def mean_squared(self, z):
        return self.row_sum(z*z)/self.counts


def payoff_ranges(chart):
    if chart.name=='perturbed':
        return np.repeat(np.ptp(chart.matrix),2)
    if chart.name=='kuhn':
        low = np.full((4,3),np.inf)
        high = np.full((4,3),-np.inf)
        for ranks in DEALS:
            show = 1 if ranks[0]>ranks[1] else -1
            a = np.array([0.,0.,0.,0.,show,1.,2.*show,-1.,2.*show])
            b = a.copy()
            for h in range(3,-1,-1):
                a[h],b[h] = a[NEXT[h]].min(),b[NEXT[h]].max()
                r = ranks[OWNERS[h]]
                low[h,r] = min(low[h,r],a[h])
                high[h,r] = max(high[h,r],b[h])
        return (high-low).ravel()
    game = chart.game
    low = np.full((game.N,3,3),np.inf)
    high = np.full_like(low,-np.inf)
    for h in range(game.N-1,-1,-1):
        if not game.ch[h]:
            w = chance(game.pub[h])
            native = np.divide(game.term[h],w,out=np.zeros_like(w),where=w>0)
            low[h] = np.where(w>0,native,np.inf)
            high[h] = np.where(w>0,native,-np.inf)
        else:
            low[h] = low[game.ch[h]].min(axis=0)
            high[h] = high[game.ch[h]].max(axis=0)
    return np.concatenate([high[h].max(axis=1-game.owner[h])-
                           low[h].min(axis=1-game.owner[h]) for h in game.ids])


class Experiment:
    def __init__(self, chart, multiplier=1., offset=None):
        self.chart = chart
        self.multiplier = multiplier
        self.offset = offset
        self.frame = Frame(chart.legal,chart.neutral)
        self.B = payoff_ranges(chart)*multiplier
        assert np.all(np.isfinite(self.B)) and np.min(self.B)>=0
        self.trivial = self.B==0
        if chart.name=='leduc':
            self.payoffs = chart.game.term*multiplier
            self.A = chart.matrix*multiplier
            self.AT = self.A.T.tocsr()
        if chart.name=='perturbed':
            self.A = chart.matrix*multiplier
        self.calls = 0

    def raw_force(self, p):
        self.calls += 1
        chart = self.chart
        if chart.name=='perturbed':
            q = np.stack((self.A@p[1],-(self.A.T@p[0])))
        elif chart.name=='kuhn':
            q,reach = tree(p[:,1].reshape(4,3))[:2]
            q = np.divide(q*self.multiplier,reach[...,None],out=np.zeros_like(q),
                          where=reach[...,None]>0).reshape(p.shape)
        else:
            q = 2*critic(chart.full_policy(p),*chart.tree,self.payoffs,chart.deck)
            q = q[chart.game.ids].reshape(p.shape)
        return q if self.offset is None else q+self.offset[:,None]

    def force(self, z, frame=None):
        frame = self.frame if frame is None else frame
        return frame.project(self.raw_force(frame.decode(z)))

    def exploit(self, plans):
        if self.chart.name=='leduc':
            x,y = plans
            return max(0.,(best_response(self.chart.rows[0],self.A@y)+
                           best_response(self.chart.rows[1],-(self.AT@x)))/4)
        return self.chart.exploit(plans)*self.multiplier


def scale_from_stats(method,B,r):
    if method=='range':
        return B
    floor = B if method=='adagrad' else EPSILON*B
    return np.sqrt(r+floor*floor)


def scale_init(method,B):
    if method=='range':
        return None
    if method=='rms':
        return B*B
    return np.zeros_like(B)


def advance_statistics(method,frame,B,r,g,probe_squared=None):
    if method=='rms':
        return BETA*r+(1-BETA)*frame.mean_squared(g)
    if method=='adagrad':
        return r+frame.mean_squared(g)
    if probe_squared is not None:
        return BETA*r+(1-BETA)*probe_squared
    return r


def normalized_update(z,m,g,s,rows,params):
    u,v,gamma = params
    scale = s[rows]
    force = np.divide(g,scale,out=np.zeros_like(g),where=scale>0)
    updated = (z+u*force+v*m)/(1+v)
    return updated,m+gamma*(updated-m)


def probe_directions(n,count,rng):
    return rng.choice([-1.,1.],size=(count,n))


def probe_sq(field,z,frame,directions):
    values = np.zeros_like(frame.dims,dtype=float)
    for v in directions:
        jvp = (field(z+DELTA*v)-field(z-DELTA*v))/(2*DELTA)
        values += frame.row_sum(jvp*jvp)
    return values/len(directions)


class LocalRun:
    def __init__(self,experiment,method,params,policy,probe_seed):
        self.ex = experiment
        self.method = method
        self.params = params
        self.rng = np.random.default_rng(probe_seed)
        self.z = experiment.frame.encode(policy)
        self.m = experiment.frame.encode(experiment.chart.neutral)
        self.r = scale_init(method,experiment.B)
        self.probe_calls = 0
        self.probe_seconds = 0.

    @property
    def s(self):
        return scale_from_stats(self.method,self.ex.B,self.r)

    def advance(self,t,field=None,seat_rows=None,policy=None):
        ex = self.ex
        frame = ex.frame
        if field is None:
            field = ex.force
            g = field(self.z) if policy is None else frame.project(ex.raw_force(policy))
        else:
            g = field(self.z)
        jvp = None
        if self.method.startswith('probe') and t%PERIOD==0:
            clock = perf_counter()
            before = ex.calls
            directions = probe_directions(len(self.z),int(self.method[-1]),self.rng)
            jvp = probe_sq(field,self.z,frame,directions)
            self.probe_calls += ex.calls-before
            self.probe_seconds += perf_counter()-clock
        self.r = advance_statistics(self.method,frame,ex.B,self.r,g,jvp)
        updated,anchor = normalized_update(self.z,self.m,g,self.s,frame.rows,self.params)
        if seat_rows is None:
            self.z,self.m = updated,anchor
        else:
            assert self.method=='range'
            selected = seat_rows[frame.rows]
            self.z[selected],self.m[selected] = updated[selected],anchor[selected]


def start_policy(chart,seed):
    rng = np.random.default_rng(seed)
    if chart.name=='perturbed':
        return rng.dirichlet(np.ones(3),size=2)
    p = chart.neutral.copy()
    if seed:
        p *= rng.uniform(.3,1.7,p.shape)
        p /= p.sum(axis=1,keepdims=True)
    return p


def invariance(chart,steps=96):
    offset = np.random.default_rng(19).uniform(-2,2,len(chart.neutral))
    report = {}
    for method in METHODS:
        p = start_policy(chart,42)
        configs = ((1.,None),(.01,None),(100.,None),(1.,offset))
        runs = [LocalRun(Experiment(chart,mul,shift),method,COMMON[0],p,192)
                for mul,shift in configs]
        keys = ('policy','magnet','exploitability','scales','stats','local_inputs')
        maxima = {key:0. for key in keys}
        for step in range(steps):
            for r in runs:
                r.advance(step)
            base = runs[0]
            for r in runs[1:]:
                ex,mul = r.ex,r.ex.multiplier
                actual = r.ex.frame.decode(r.z)
                expected = base.ex.frame.decode(base.z)
                scores = (ex.exploit(chart.realization(actual))/mul,
                          base.ex.exploit(chart.realization(expected)))
                for key,err in zip(keys[:-1],(max(abs(actual-expected).ravel()),
                       max(abs(r.m-base.m)),abs(scores[0]-scores[1]),
                       np.max(abs(r.s/mul-base.s)/np.maximum(1.,abs(base.s))),
                       (np.max(abs(r.r/mul**2-base.r)/np.maximum(1.,abs(base.r))) if r.r is not None else 0.))):
                    maxima[key] = max(maxima[key],float(err))
            factors = np.geomspace(.01,100,len(base.s))
            g = base.ex.force(base.z)
            a = normalized_update(base.z,base.m,g,base.s,base.ex.frame.rows,COMMON[0])
            b = normalized_update(base.z,base.m,g*factors[base.ex.frame.rows],
                                  base.s*factors,base.ex.frame.rows,COMMON[0])
            maxima['local_inputs'] = max(maxima['local_inputs'],float(np.max(np.abs(np.array(a)-b))))
        report[method] = maxima
        assert max(maxima.values())<1e-7,(chart.name,method,maxima)
    return report


def jacobian(fun,z):
    shifts = np.eye(len(z))*DELTA
    return np.column_stack([(fun(z+d)-fun(z-d))/(2*DELTA) for d in shifts])


def spectrum(K):
    eigenvalues = np.linalg.eigvals(K)
    neutral = abs(eigenvalues)<1e-7
    freq = abs(eigenvalues.imag[abs(eigenvalues.imag)>1e-7])
    real = eigenvalues.real
    singular = np.linalg.norm(K,2)
    nonnormal = np.linalg.norm(K.T@K-K@K.T,'fro')/max(np.linalg.norm(K,'fro')**2,1e-30)
    return dict(eig=[[float(x.real),float(x.imag)] for x in eigenvalues],
                frequency_range=[float(freq.min()),float(freq.max())] if len(freq) else None,
                ratio=float(freq.max()/freq.min()) if len(freq) else None,
                real_range=[float(real.min()),float(real.max())],neutral=int(neutral.sum()),
                kernel_norm=float(singular),nonnormality=float(nonnormal),
                real_only=int(np.sum((~neutral)&(abs(eigenvalues.imag)<=1e-7))))


def coupled_report(J,peak=True):
    values = np.linalg.eigvals(J)
    transverse = abs(values-1)>1e-7
    powers = (1,2,4,8,16,32) if peak else (1,)
    return dict(radius=float(max(abs(values))),unit_modes=int(sum(~transverse)),
                transverse_radius=float(max(abs(values[transverse]),default=0.)),
                peak_power=float(max(np.linalg.norm(np.linalg.matrix_power(J,k),2) for k in powers)),
                powers=list(powers))


def optimized_controls(K):
    modes = np.linalg.eigvals(K)
    modes = modes[abs(modes)>1e-7]
    def radius(x):
        u,v,gamma = np.exp(x[0]),np.exp(x[1]),x[2]
        return float(max(mode_radius(modes,u,v/u,gamma),default=0.))
    result = differential_evolution(radius,[(-7,5),(-7,5),(.01,.99)],seed=92,tol=1e-7,maxiter=150)
    u,v,gamma = np.exp(result.x[0]),np.exp(result.x[1]),result.x[2]
    return (u,v,gamma),float(result.fun)


def augmented(ex,frame,z,K,method,params,r,reference,full=False):
    field = lambda x: ex.force(x,frame)
    B = ex.B
    g = field(z)
    count = int(method[-1]) if method.startswith('probe') else 0
    directions = probe_directions(len(z),count,np.random.default_rng(192)) if count else None
    h = probe_sq(field,z,frame,directions) if count else None
    # Choose a steady statistic where one exists at the evaluation
    # point. Full inactive forces may still move policy and magnet.
    if method=='rms':
        r = frame.mean_squared(g)
    if count:
        r = h
    r_next = advance_statistics(method,frame,B,r,g,h)
    s = scale_from_stats(method,B,r_next)
    n = len(z)
    local_rows = np.flatnonzero(frame.dims)
    row_indices = np.searchsorted(local_rows,frame.rows)
    row_norm = np.where(B>0,B*B,1.)
    m = z.copy()
    u,v,gamma = params
    # Relative statistic coordinates r/B² preserve payoff dimensions.
    local = len(local_rows)
    steady = not np.any(abs(g)>1e-9)
    if method not in ('rms','adagrad','probe1','probe4'):
        raise ValueError(method)
    derivative = np.zeros((len(B),n))
    if count:
        def stat(x):
            return probe_sq(field,x,frame,directions)/row_norm
        derivative = (1-BETA)*jacobian(stat,z)
        decay = BETA
    else:
        for k,row in enumerate(frame.rows):
            derivative[row] += 2*g[k]*K[k]/frame.counts[row]
        derivative /= row_norm[:,None]
        decay = BETA if method=='rms' else 1.
        derivative *= 1-decay if method=='rms' else 1.
    scale = s[frame.rows]
    gradient_scale = np.divide(g*row_norm[frame.rows],2*scale**3,
                               out=np.zeros_like(g),where=scale>0)
    Kscaled = np.divide(K,scale[:,None],out=np.zeros_like(K),where=scale[:,None]>0)
    dz = (np.eye(n)+u*(Kscaled-gradient_scale[:,None]*derivative[frame.rows]))/(1+v)
    dm = v/(1+v)*np.eye(n)
    dr = np.zeros((n,local))
    dr[np.arange(n),row_indices] = -u/(1+v)*decay*gradient_scale
    dt = derivative[local_rows]
    J = np.block([[dz,dm,dr],[gamma*dz,(1-gamma)*np.eye(n)+gamma*dm,gamma*dr],
                  [dt,np.zeros((local,n)),decay*np.eye(local)]])
    initial = np.r_[z,m,r[local_rows]/row_norm[local_rows]]
    def map_state(x):
        zz,mm,rs = x[:n],x[n:2*n],x[2*n:]
        unscaled = r.copy()
        unscaled[local_rows] = rs*row_norm[local_rows]
        gg = field(zz)
        hh = probe_sq(field,zz,frame,directions) if count else None
        updated = advance_statistics(method,frame,B,unscaled,gg,hh)
        new,anchor = normalized_update(zz,mm,gg,scale_from_stats(method,B,updated),frame.rows,params)
        return np.r_[new,anchor,updated[local_rows]/row_norm[local_rows]]
    direction = np.random.default_rng(18).normal(size=len(J))
    if method=='adagrad':
        # At r=0, keep numerical checks within the statistic domain.
        direction[2*n:] = 0.
    direction /= np.linalg.norm(direction)
    numerical = (map_state(initial+1e-5*direction)-map_state(initial-1e-5*direction))/2e-5
    diagnostic = coupled_report(J,peak=not full)
    diagnostic.update(check=float(np.max(abs(numerical-J@direction))),
                      residual=float(np.linalg.norm(map_state(initial)-initial)),
                      active_force_fixed=steady,statistic_dimension=local,reference=reference)
    if count:
        # Between refreshes r is held fixed. Compose the exact frozen
        # reference inter-refresh derivative with one seeded refresh.
        no_refresh = np.block([
            [(np.eye(n)+u*Kscaled)/(1+v),dm,dr/decay],
            [gamma*(np.eye(n)+u*Kscaled)/(1+v),(1-gamma)*np.eye(n)+gamma*dm,gamma*dr/decay],
            [np.zeros((local,n)),np.zeros((local,n)),np.eye(local)]])
        if not full and steady:
            cycle = np.linalg.matrix_power(no_refresh,PERIOD-1)@J
            diagnostic['fixed_seed_cycle'] = coupled_report(cycle,peak=False)
    return diagnostic


def analyze(ex,method_scales,parameters):
    chart = ex.chart
    active = Frame(chart.support,chart.face)
    clock = perf_counter()
    before = ex.calls
    z = active.encode(chart.face)
    field = lambda x: ex.force(x,active)
    K = jacobian(field,z)
    Z = np.sqrt(active.row_sum(np.sum(K*K,axis=1)))
    full = ex.frame
    p = chart.face.copy()
    if chart.name=='kuhn':
        p = (1-1e-4)*p+1e-4*chart.neutral
    full_z = full.encode(p)
    full_field = lambda x: ex.force(x,full)
    full_K = jacobian(full_field,full_z)
    fixed_scales = {'original':np.ones_like(ex.B),'range':ex.B,
                    'susceptibility-oracle':np.sqrt(Z*Z+(EPSILON*ex.B)**2),
                    **method_scales}
    details = {}
    for name,s in fixed_scales.items():
        effective = s[active.rows]
        normalized = np.divide(K,effective[:,None],out=np.zeros_like(K),where=effective[:,None]>0)
        info = spectrum(normalized)
        params,radius = optimized_controls(normalized)
        u,v,gamma = params
        info.update(optimized=list(params),minimax_radius=radius,
                    optimized_coupled=coupled_report(coupled(normalized,u,v/u,gamma)))
        applied = parameters.get(name,COMMON[0])
        if name=='original':
            # Original conditional Q uses native chip units.
            eta,alpha,gamma = chart.params
            applied = (eta,eta*alpha,gamma)
        u,v,gamma = applied
        info.update(applied=applied,applied_coupled=coupled_report(coupled(normalized,u,v/u,gamma)),
                    scales=s.tolist())
        details[name] = info
    augmented_reports = {}
    for method in ('rms','adagrad','probe1','probe4'):
        scale = method_scales[method]
        if method=='adagrad':
            r = np.maximum(scale*scale-ex.B**2,0.)
        else:
            r = scale_init(method,ex.B)
        params = parameters.get(method,COMMON[0])
        augmented_reports[method] = dict(
            face=augmented(ex,active,z,K,method,params,r,'restricted equilibrium face'),
            full=augmented(ex,full,full_z,full_K,method,params,r,
                           'interior matrix equilibrium' if chart.name=='perturbed'
                           else 'trembled poker reference',full=True))
    static_full = np.divide(full_K,ex.B[full.rows,None],out=np.zeros_like(full_K),
                            where=ex.B[full.rows,None]>0)
    u,v,gamma = parameters['range']
    feedback = full_field(full_z)
    reference_label = ('interior matrix equilibrium' if chart.name=='perturbed'
                       else 'trembled poker reference')
    inactive = chart.legal & ~chart.support
    inactive_delta = None
    if inactive.any():
        zz,_ = normalized_update(full_z,full_z,feedback,ex.B,full.rows,(u,v,gamma))
        inactive_delta = float(np.max(abs(full.decode(zz)[inactive]-p[inactive])))
    exact_full = full.row_sum(np.sum(full_K*full_K,axis=1))
    full_probe_report = {}
    for k in (1,4):
        samples = []
        first = ex.calls
        tick = perf_counter()
        for seed in range(16):
            direction = probe_directions(len(full_z),k,np.random.default_rng(seed))
            estimate = probe_sq(full_field,full_z,full,direction)
            samples.append(float(np.linalg.norm(estimate-exact_full)/
                                 max(1e-30,np.linalg.norm(exact_full))))
        full_probe_report[str(k)] = dict(median_relative_error=float(np.median(samples)),
                                         min_relative_error=min(samples),max_relative_error=max(samples),
                                         joint_critic_calls=ex.calls-first,seconds=perf_counter()-tick)
    inactive_force = None
    if inactive.any():
        # Advantage of each inactive action against the best currently
        # supported action, in the same units as the critic.
        q = ex.raw_force(p)
        inactive_force = (q-np.max(np.where(chart.support,q,-np.inf),axis=1)[:,None])[inactive]
        inactive_force = [float(inactive_force.min()),float(inactive_force.max())]
    return dict(face_coordinates=len(z),full_coordinates=len(full_z),payoff_ranges=ex.B.tolist(),
                inactive_count=int(inactive.sum()),inactive_advantage_range=inactive_force,
                inactivity_one_step_static=inactive_delta,
                face_force_residual=float(np.max(abs(field(z)))),
                reference_joint_critic_calls=ex.calls-before,seconds=perf_counter()-clock,
                fixed=details,augmented=augmented_reports,
                static_full=dict(reference=reference_label,
                                 **coupled_report(coupled(static_full,u,v/u,gamma),peak=False)),
                exact_active_block_norms=Z.tolist(),
                exact_full_block_norms=np.sqrt(exact_full).tolist(),probe_errors=full_probe_report)


def pilot(chart):
    """Cold-search parameters on a held-out start, with exact short tails."""
    sets = [*COMMON, (.03,.03,.05),(.10,.03,.25),(.30,.03,.25),
            (.30,.30,.05),(.70,.15,.35),(.70,.50,.20),(1.5,.20,.35)]
    costs = []
    results = {}
    snapshots = {}
    clock = perf_counter()
    p = start_policy(chart,123)
    for method in METHODS:
        for params in sets:
            local = LocalRun(Experiment(chart),method,params,p,523)
            scores = []
            for t in range(768):
                local.advance(t)
                if t>=512 and t%8==0:
                    plans = chart.realization(local.ex.frame.decode(local.z))
                    scores.append(local.ex.exploit(plans))
            loss = float(np.exp(np.mean(np.log(np.maximum(scores,1e-15)))))
            costs.append(dict(method=method,params=params,tail_geomean=loss,
                              critic_calls=local.ex.calls,probe_calls=local.probe_calls))
            if method not in results or loss<results[method][0]:
                results[method] = loss,params
                snapshots[method] = local.s.copy()
    return {k:v[1] for k,v in results.items()},snapshots,dict(seconds=perf_counter()-clock,arms=costs)


def cold_run(chart,method,params,seed,seconds,writer,alternating=False):
    ex = Experiment(chart)
    p = start_policy(chart,seed)
    local = LocalRun(ex,method,params,p,seed+523)
    running = None
    current,average = Gate(),Gate()
    boundary = []
    clock = perf_counter()
    step = 0
    owners = np.repeat(np.asarray(chart.game.owner)[chart.game.ids],3) if alternating else None
    while True:
        p = ex.frame.decode(local.z)
        plans = chart.realization(p)
        if running is None:
            running = [np.zeros_like(x) for x in plans]
        for total,x in zip(running,plans):
            total += (step+1)*x
        cur = ex.exploit(plans)
        avg = ex.exploit(tuple(total/((step+1)*(step+2)/2) for total in running))
        elapsed = perf_counter()-clock
        current.observe(cur,step,elapsed)
        average.observe(avg,step,elapsed)
        if step<8 or step in (32,64,128,256,512) or step%500==0 or elapsed>=seconds:
            inactive = float(np.max(p[chart.inactive],initial=0.))
            anchor = float(np.max(ex.frame.decode(local.m)[chart.inactive],initial=0.))
            boundary.append((step,inactive))
            writer.writerow([step,elapsed,cur,avg,ex.calls,local.probe_calls,inactive,anchor])
        if elapsed>=seconds:
            break
        if alternating:
            for seat in (0,1):
                local.advance(step,seat_rows=(owners==seat))
        else:
            local.advance(step,policy=p)
        step += 1
    return dict(seed=seed,steps=step,elapsed=elapsed,current=cur,average=avg,
                best_current=current.best,best_average=average.best,gate=current.start,
                gate_confirmed=current.confirm,average_gate=average.start,
                average_gate_confirmed=average.confirm,
                final_inactive=inactive,final_magnet_inactive=anchor,
                max_sampled_inactive=max(x[1] for x in boundary),
                joint_critic_calls=ex.calls,critic_seat_equivalents=2*ex.calls,
                probes=local.probe_calls,probe_seat_equivalents=2*local.probe_calls,
                probe_seconds=local.probe_seconds,br_work=2*(step+1)*chart.score_calls,
                extra_persistent_scale_scalars=len(ex.B) if method!='range' else 0)


def check_report(chart,selected,snapshots):
    # Normalization snapshots come from the held-out cold pilot, while
    # susceptibility-oracle scales are computed on the reference face.
    return analyze(Experiment(chart),{k:v for k,v in snapshots.items() if k!='range'},selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    parser.add_argument('game',choices=('perturbed','kuhn','leduc'))
    parser.add_argument('--budget',type=float)
    parser.add_argument('--diagnostics-only',action='store_true')
    parser.add_argument('--alternating',action='store_true')
    parser.add_argument('--only-tuned',nargs='+',choices=METHODS)
    parser.add_argument('--use-pilot',type=Path)
    args = parser.parse_args()
    if args.alternating and not (args.game=='leduc' and args.use_pilot):
        parser.error('--alternating requires Leduc and --use-pilot')
    budgets = {'perturbed':.30,'kuhn':.35,'leduc':2.5}
    budget = args.budget or budgets[args.game]
    seeds = (42,7) if args.game=='perturbed' else (0,42,7)
    args.output.mkdir(parents=True,exist_ok=False)
    chart = GameChart(args.game)
    chart.warmup()
    if args.use_pilot:
        reused = json.loads(args.use_pilot.read_text())
        selected = reused['selected']
        snapshots = {k:np.array(v) for k,v in reused['snapshots'].items()}
        pilot_data = reused['pilot']
    else:
        selected,snapshots,pilot_data = pilot(chart)
    top = dict(game=args.game,budget=budget,common=COMMON,selected=selected,
               snapshots={k:v.tolist() for k,v in snapshots.items()},pilot=pilot_data)
    if not args.diagnostics_only:
        (args.output/'pilot.json').write_text(json.dumps(top,separators=(',',':'))+'\n')
    if args.diagnostics_only:
        top['invariance'] = invariance(chart)
        top['diagnostics'] = check_report(chart,selected,snapshots)
    else:
        runs = []
        with gzip.open(args.output/'curves.csv.gz','wt',newline='') as f:
            writer = csv.writer(f,lineterminator='\n')
            writer.writerow(['method','config','seed','step','seconds','exploitability','average',
                             'joint_critic_calls','probe_joint_critic_calls','inactive','magnet_inactive'])
            class Prefix:
                def writerow(self,row):
                    writer.writerow([method,config,seed,*row])
            settings = ([(c,m,p) for c,p in [('common-1',COMMON[0]),('common-2',COMMON[1])]
                         for m in METHODS]+[('tuned',m,selected[m]) for m in METHODS])
            if args.only_tuned:
                settings = [('tuned',m,selected[m]) for m in args.only_tuned]
            if args.alternating:
                settings = [('alternating-tuned','range',selected['range'])]
            for config,method,params in settings:
                for seed in seeds:
                    result = cold_run(chart,method,params,seed,budget,Prefix(),args.alternating)
                    runs.append(dict(method=method,config=config,params=params,**result))
                print(method,config,[(r['gate'],r['current'],r['average'])
                                     for r in runs[-len(seeds):]],flush=True)
        top['runs'] = runs
    if args.diagnostics_only:
        with gzip.open(args.output/'summary.json.gz','wt') as f:
            json.dump(top,f,separators=(',',':'))
    else:
        (args.output/'summary.json').write_text(json.dumps(top,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
