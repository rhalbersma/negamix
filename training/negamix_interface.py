# SPDX-License-Identifier: BSL-1.0
"""Stable inference and checkpoint interface to the three-headed NegamixNNUE (see docs/negamix-interface.md).

    from negamix_interface import Negamix
    nx = Negamix.load('results/quantal-logspace/E-quantal-log-1024/leduc-0/checkpoint.pt.gz')
    out = nx.infer()                                   # belief, values, policy at every public state
    pi = nx.policy('learned')                          # deployed (perturbed) behavioural strategy, row form
    nx.exploitability('learned')                       # exact, original game, native units (Leduc: BB/hand)

Everything is exhaustive: the games are the six exhaustive benchmarks (and later LD6), every public state is
enumerated, and exploitability is exact. Two topologies are equivalent and interchangeable (bitwise, tested):
'materialized' (explicit history arrays) and 'procedural' (rules-engine traversal; needs the public chart).
"""

from dataclasses import asdict
import gzip
from pathlib import Path

import numpy as np
import torch

from closed_loop_cfr import Experiment
from generic_neural_tree import policy as average_policy
from negamix_nnue import derived_values
from nnue_loop import NNUELoop, Setup, deployed_policy, deployed_policy_log, measure, snapshot_targets
from perturbation import action_values

CONTEXTS = ('teacher', 'own', 'learned')
_MODE = dict(teacher='snapshot', own='own', learned='learned')


def checkpoint_metadata(path):
    """Configuration and progress of a checkpoint without building the game: dict(cfg, setup, progress,
    fits_done, schedule_rounds, has_proposal_net)."""
    with gzip.open(path, 'rb') as s:
        data = torch.load(s, weights_only=False)
    return dict(cfg=data['cfg'], setup=data['setup'], progress=data['progress'],
                fits_done=data.get('fits_done'), schedule_rounds=data.get('schedule_rounds'),
                has_proposal_net=data.get('current') is not None)


class Negamix:
    """A loaded NegamixNNUE run: game adapter, playing network, setup, external strategic state."""

    def __init__(self, run):
        self.run = run
        self.game, self.net, self.setup = run.game, run.playing, run.setup

    # -- construction -------------------------------------------------------------------------------------
    @classmethod
    def load(cls, path, topology=None, chart=None):
        """Load a checkpoint. `topology` defaults to the checkpoint's own; switching topology needs `chart`
        for 'procedural' (the public chart, e.g. results/four-quadrant-convergence/charts/<game>.npz)."""
        meta = checkpoint_metadata(path)
        cfg = Experiment(**meta['cfg'])
        source = cfg.topology
        if topology is not None and topology != source:
            from dataclasses import replace
            cfg = replace(cfg, topology=topology)
        if cfg.topology == 'procedural' and chart is None:
            chart = Path(__file__).resolve().parent.parent/'results/four-quadrant-convergence/charts'/f'{cfg.game}.npz'
        run = NNUELoop(cfg, Setup(**meta['setup']), chart if cfg.topology == 'procedural' else None)
        if Setup(**meta['setup']).phase == 'A':          # phase-A checkpoints hold no resumable loop state
            with gzip.open(path, 'rb') as s:
                data = torch.load(s, weights_only=False)
            run.playing.load_state_dict(data['playing'])
            run.state = data['state']
        else:
            run.restore(path, switch_topology=cfg.topology != source)
        return cls(run)

    def save(self, path):
        """Write a checkpoint in the standard format (see docs); resumable by nnue_loop.py and `load`."""
        self.run.save(Path(path), measure(self.run))

    # -- public structure -----------------------------------------------------------------------------------
    @property
    def rows(self):
        """Behavioural-strategy row index: (public state, private type) of each information set, [rows, 2]."""
        return np.stack((self.game.row_obs, self.game.row_rank), axis=1)

    def legal(self):
        """[public states, A] legal-action mask."""
        return self.game.legal

    # -- inference -------------------------------------------------------------------------------------------
    @torch.no_grad()
    def infer(self, ranges=None):
        """Network outputs at every public state.
        ranges: optional [N, 2, T] range factors overriding the belief head (e.g. exact or search beliefs);
        None uses the learned belief head (the autonomous context).
        Returns numpy arrays: learned_ranges [N,2,T], ranges [N,2,T] (those consumed), joint [N,T,T] (normalized
        public belief), impossible [N], values [N,2,T] (conditional continuation values, units of the game's
        maximum payoff, own perspective), policy [N,2,T,A] (unperturbed policy head), policy_rows [rows, A]."""
        g = self.game
        type_mask = torch.from_numpy(np.stack((g.chance.sum(2) > 0, g.chance.sum(1) > 0), axis=1))
        r = None if ranges is None else torch.as_tensor(ranges, dtype=torch.float64)
        out = self.net(g.features, torch.from_numpy(g.chance), type_mask, torch.from_numpy(g.legal), r)
        res = {k: out[k].numpy() for k in ('learned_ranges', 'ranges', 'joint', 'impossible', 'values', 'policy')}
        res['policy_rows'] = res['policy'][g.row_obs, g.seat[g.row_obs], g.row_rank]
        return res

    def counterfactual_values(self, values, joint, cf_mass):
        """Derived quantities (no extra head): scalar public-state values and CFVs = cf_mass * values, where
        cf_mass [N,2,T] is the absolute counterfactual reach mass supplied by the caller's strategic solver."""
        scalar, cfv = derived_values(torch.as_tensor(values), torch.as_tensor(joint), torch.as_tensor(cf_mass))
        return scalar.numpy(), cfv.numpy()

    def teacher(self):
        """Exact targets of the run's strategy snapshot (realization average in phases A-D, current iterate in
        E), with the run's perturbation; requires the exhaustive scaffolding (oracle)."""
        return snapshot_targets(self.game, self.run.snapshot_policy(), self.setup.tremble, self.setup)

    def action_values(self, source='self'):
        """Exact conditional action values Q(I, a) by exhaustive evaluation: 'self' = of the network's own
        unperturbed learned-belief policy (no teacher information, but an exhaustive evaluator), 'teacher' = of
        the strategy snapshot (oracle). Returns ([rows, A], defined [rows])."""
        if source == 'teacher':
            return action_values(self.game, self.run.snapshot_policy())
        return action_values(self.game, self.infer()['policy_rows'])

    def policy(self, context='learned', perturbed=True):
        """Deployed behavioural strategy in row form [rows, A] under a belief context:
        'teacher' (exact snapshot beliefs; oracle), 'own' (exact posterior of the network's own policy;
        exhaustive), 'learned' (belief head; autonomous). perturbed=False returns the unperturbed policy head
        under the same context (the contexts themselves are still those of the perturbed propagation)."""
        if context not in CONTEXTS:
            raise ValueError(context)
        mode = _MODE[context]
        teacher = self.teacher()
        ranges = teacher.tensors(self.game)['ranges']
        if self.setup.classic():
            p, out = deployed_policy(self.game, self.net, mode, ranges, self.setup.tremble)
            if perturbed:
                return p
            eps = self.setup.tremble
            legal = self.game.legal[self.game.row_obs][:, :p.shape[1]]
            return (p - eps*legal/legal.sum(1, keepdims=True))/(1 - eps) if eps else p
        values = teacher.action_values if (context == 'teacher' or self.setup.q_source == 'oracle') else (
            self.action_values('self') if self.setup.perturbation == 'quantal' else None)
        p, out = deployed_policy_log(self.game, self.net, mode, self.setup, ranges, values)
        return p if perturbed else np.exp(out['log_policy_rows'])

    def exploitability(self, context='learned', perturbed=True):
        """Exact exploitability (half NashConv) in the original game, native units."""
        return self.run.backend.exploit(self.policy(context, perturbed))

    def strategic_state(self):
        """External PDCFR+ state in row form: dict(current, regret, average_numerator, innovation, average)."""
        p, r, avg, inn = self.run.state
        return dict(current=p, regret=r, average_numerator=avg, innovation=inn,
                    average=average_policy(avg, self.game.game.counts))

    def describe(self):
        return dict(game=self.game.name, topology=self.run.cfg.topology, setup=asdict(self.setup),
                    rounds=self.run.rounds, fits=self.run.fits_done, public_states=len(self.game.seat),
                    rows=len(self.game.row_obs), types=self.game.channels, actions=self.game.width,
                    parameters=sum(p.numel() for p in self.net.parameters()))
