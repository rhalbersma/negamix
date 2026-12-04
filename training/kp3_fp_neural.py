# SPDX-License-Identifier: BSL-1.0
"""Representation ladder for the direct logit-gradient learner (NeuRD form), policy only.

  R1  free logits [12, 2] as a trainable tensor (must equal tabular R0 exactly under SGD)
  R2  one-hot infoset (12) -> linear layer (weights + shared bias)
  R3  one-hot infoset (12) -> tanh hidden layer (16 or 32) -> 2 logits
  R4  the existing NegamixNNUE (44,888 parameters), read in its 'learned' context (no range inputs)

Update (one SGD/Adam step per strategic iteration, no target fitting, no closure, no average net):
    loss = - sum_{I,a} z(I,a) * sg(A(I,a))  +  (alpha / 2) sum_{I in batch, a} (zc(I,a) - sg(zm(I,a)))^2
z the network logits, zc the per-infoset centred logits, A the centred counterfactual-value estimate
(or 2 g_t - g_{t-1} for the optimistic rule), zm the logits of a magnet network whose parameters follow an EMA
theta_m += gamma (theta - theta_m) (alpha = 0: plain NeuRD / Hedge).  With R1 and SGD at learning rate eta
the update is theta += eta (A - alpha (theta - m)): exactly `kp3_fp.Tabular` rules hedge / ohedge / mmd.
The regulariser is applied only at infosets with a nonzero estimate (the sampled ones under S3).
"""
import copy

import numpy as np
import torch

from autonomous_kp3 import OWNER, probabilities, own_reach, realization_average

torch.set_num_threads(1)


class NNUEWrap(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        from belief_bootstrap_game import Benchmark
        from negamix_nnue import NegamixNNUE
        g = self.g = Benchmark('kuhn')
        self.net = NegamixNNUE(len(g.features.vocabulary), g.channels, g.width, joint_input=True).double()
        self.net.initialize(30_000 + seed)
        self.compat = torch.from_numpy(g.chance)
        self.type_mask = torch.from_numpy(np.stack((g.chance.sum(2) > 0, g.chance.sum(1) > 0), axis=1))
        self.legal = torch.from_numpy(g.legal)
        self.idx = (torch.arange(4), torch.from_numpy(OWNER))

    def forward(self, x=None):
        out = self.net(self.g.features, self.compat, self.type_mask, self.legal, None)
        return out['policy_logits'][self.idx].reshape(12, 2)


class FreeLogits(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.z = torch.nn.Parameter(torch.zeros(12, 2, dtype=torch.float64))

    def forward(self, x=None):
        return self.z


def make_model(rep, seed, hidden=32):
    torch.manual_seed(seed)
    if rep == 'R1':
        return FreeLogits()
    if rep == 'R2':
        m = torch.nn.Linear(12, 2).double()
        torch.nn.init.zeros_(m.weight); torch.nn.init.zeros_(m.bias)
        return m
    if rep == 'R3':
        return torch.nn.Sequential(torch.nn.Linear(12, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, 2)).double()
    if rep == 'R4':
        return NNUEWrap(seed)
    raise ValueError(rep)


class Neural:
    """Same interface as kp3_fp.Tabular."""

    def __init__(self, rep, rule='mmd', eta=1., alpha=0., gamma=0., opt='sgd', seed=0, hidden=32, lr=None, reg='seen', clip=None):
        self.rep, self.rule, self.eta, self.alpha, self.gamma = rep, rule, eta, alpha, gamma
        self.model = make_model(rep, seed, hidden)
        self.x = torch.eye(12, dtype=torch.float64)
        self.magnet = copy.deepcopy(self.model).requires_grad_(False) if alpha > 0 else None
        P = list(self.model.parameters())
        self.reg, self.clip = reg, clip
        if lr in ('ntk', 'ntkmax'):
            # strategic step eta kept distinct from the optimiser lr: lr = eta / mean_I |d z(I,0) / d theta|^2,
            # so the self-influence of a logit-gradient step equals eta (as in R0) at initialisation
            z = self.logits()
            d = [sum(float((gp ** 2).sum()) for gp in torch.autograd.grad(z[i, 0], P, retain_graph=True,
                                                                          allow_unused=True) if gp is not None)
                 for i in range(12)]
            self.ntk_diag = float(np.mean(d))
            J = np.stack([np.concatenate([(gp if gp is not None else torch.zeros_like(p)).reshape(-1).numpy()
                                          for gp, p in zip(torch.autograd.grad(z.reshape(-1)[k], P, retain_graph=True,
                                                                               allow_unused=True), P)])
                          for k in range(24)])
            K = J @ J.T
            Kc = K.reshape(12, 2, 12, 2)
            Kc = (Kc[:, 0] - Kc[:, 1])[:, :, 0] - (Kc[:, 0] - Kc[:, 1])[:, :, 1]   # centred-logit kernel [12,12]
            ev = np.linalg.eigvalsh(Kc / 2)
            self.ntk_max, self.ntk_cond = float(ev.max()), float(ev.max() / max(ev.min(), 1e-300))
            lr = eta / (self.ntk_diag if lr == 'ntk' else self.ntk_max)
        lr = eta if lr is None else lr
        self.lr = lr
        self.opt = torch.optim.SGD(P, lr=lr) if opt == 'sgd' else torch.optim.Adam(P, lr=lr)
        self.polyak = copy.deepcopy(self.model).requires_grad_(False)   # linear-weight parameter average (deploy)
        self.g_prev = np.zeros((4, 3, 2))
        self.acc = np.zeros((4, 3, 2))
        self.t = self.fwd = self.bwd = self.updates = 0

    def logits(self, model=None):
        return (model or self.model)(self.x)

    def sigma(self):
        with torch.no_grad():
            z = self.logits().numpy().reshape(4, 3, 2)
        self.fwd += 1
        return probabilities(z)

    def update(self, g):
        self.t += 1
        sig = self.sigma()
        self.acc += self.t * own_reach(sig)[..., None] * sig       # tabular diagnostic average (observer only)
        A = g - g.mean(-1, keepdims=True)
        if self.rule == 'ohedge':
            A, self.g_prev = 2 * A - self.g_prev, A
        z = self.logits()
        if self.clip is not None:
            # NeuRD logit threshold: no push beyond +-clip (centred logit) in the direction of the advantage
            zc = (z - z.mean(1, keepdim=True)).detach().numpy().reshape(4, 3, 2)
            A = np.where(((A > 0) & (zc >= self.clip)) | ((A < 0) & (zc <= -self.clip)), 0., A)
        A = torch.from_numpy(A.reshape(12, 2))
        loss = -(z * A).sum()
        if self.magnet is not None:
            seen = torch.from_numpy((np.abs(g).reshape(12, 2).sum(1) > 0 if self.reg == 'seen' else np.ones(12)).astype(float))[:, None]
            with torch.no_grad():
                zm = self.logits(self.magnet)
                zm = zm - zm.mean(1, keepdim=True)
            zc = z - z.mean(1, keepdim=True)
            loss = loss + .5 * self.alpha * (seen * (zc - zm) ** 2).sum()
            self.fwd += 1
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        self.fwd += 1; self.bwd += 1; self.updates += 1
        with torch.no_grad():
            if self.magnet is not None:
                for pm, p in zip(self.magnet.parameters(), self.model.parameters()):
                    pm += self.gamma * (p - pm)
            for pa, p in zip(self.polyak.parameters(), self.model.parameters()):
                pa += 2. / (self.t + 1.) * (p - pa)

    def deploy(self):
        """Policy of the Polyak (linear-weight) parameter average: the saved neural deployment, no fitting."""
        with torch.no_grad():
            return probabilities(self.logits(self.polyak).numpy().reshape(4, 3, 2))

    def warm_start(self, target_logits, steps=4000):
        """Fit the network to given centred logits [4,3,2] (supervised, before self-play; the 'certified' state),
        then copy it into the magnet. Returns the max centred-logit error of the fit."""
        T = torch.from_numpy(target_logits.reshape(12, 2))
        opt = torch.optim.Adam(self.model.parameters(), lr=1e-2)
        for _ in range(steps):
            z = self.logits(); zc = z - z.mean(1, keepdim=True)
            loss = ((zc - T) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if self.magnet is not None:
            self.magnet.load_state_dict(self.model.state_dict())
        self.polyak.load_state_dict(self.model.state_dict())
        with torch.no_grad():
            z = self.logits(); return float(((z - z.mean(1, keepdim=True)) - T).abs().max())

    def average(self):
        return realization_average(self.acc)

    def counts(self):
        return dict(forward=self.fwd, backward=self.bwd, optimizer_updates=self.updates,
                    parameters=int(sum(p.numel() for p in self.model.parameters())))
