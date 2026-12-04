# SPDX-License-Identifier: BSL-1.0
"""NeuRD operators: the strategic operator separated from the NeuRD bridge, on MP, RPS* and KP3.

Factorisation (docs/neurd-operators.md):
  bridge     NeuRD, always: loss = - sum_{I,a} z(I,a) sg(d(I,a)), one optimiser step per iteration, so with SGD at
             lr = eta / lambda_max(K_c)   (K_c = centred-logit NTK at initialisation)
             delta_theta = lr J^T d  and  delta_z ~= lr J J^T d.  Free logits: K_c = centring projector, lambda_max = 1,
             so the update is exactly the tabular logit update with step eta.
  operator   d is the strategic direction (step size carried by the learning rate):
               A hedge        d = g_t                         + linear (realization-weighted) averaging
               B ohedge       d = 2 g_t - g_{t-1}             + averaging
               C hedge-dim    d = g_t,             lr_t = lr (1 + t/tau)^-1/2
               D ohedge-dim   d = 2 g_t - g_{t-1}, lr_t = lr (1 + t/tau)^-1/2
               E mmd          d = g_t - alpha (zc - zc_m), magnet parameters theta_m += gamma (theta - theta_m)
                              (moving magnet; over network parameters this is an EMA heuristic, NOT tabular MMD)
             g_t is the per-infoset centred counterfactual-value estimate.
  signal     'exact' full-width counterfactual values (labelled diagnostic, outside (0,0)) or 'sampled'
             strict outcome sampling (one trajectory per game, importance weighted; (0,0)).

Deployments, all computed every checkpoint for every arm:
  current   the network itself
  average   (a) tabular realization-weighted average of the current policies; observer/reference only, never
            a certificate and never fed to the learner
  polyak    (b) linear-weight parameter average of the network (deployable)
  imit      (c) a second network of the same architecture trained only on sampled play by weighted cross
            entropy on the played actions, with weight  w_t * pi_i^sigma(<k) sigma(a_k|I) / (q(<k) q(a_k|I))
            (own reach of the target, exploration-corrected action ratio, inverse played reach of the history
            including the opponent, linear temporal weight w_t = t).  Derivation and contracts A/B/C in the doc
            and test_neurd_ops.py.  The sampled (I, a, weight) stream is stored as its sufficient statistic
            S[I, a] (sum of weights), which gives the same cross-entropy loss as replaying the stream.
"""
import copy
import io
import time
from types import SimpleNamespace

import numpy as np
import torch

import autonomous_kp3 as K
from autonomous_kp3_vr import simulate_deals, os_contributions
from matrix_ladder import GAMES

torch.set_num_threads(1)
THRESHOLDS = (1e-1, 1e-2, 1e-3)          # plus the game's variance reference, appended per game
VAR_REF = {'MP': .2101e-3, 'RPS*': .05614e-3, 'KP3': .2473e-3}


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


# ================================================================ games (layout [n_infosets, n_actions])
class KP3:
    name, n, A, eps = 'KP3', 12, 2, .1

    def exact(self, s):
        return K.cfv_exact(s.reshape(4, 3, 2)).reshape(12, 2)

    def hnc(self, s):
        return K.half_nashconv(s.reshape(4, 3, 2))

    def hnc_independent(self, s):
        return K.audit_half_nashconv(s.reshape(4, 3, 2))

    def reach(self, s):
        return K.own_reach(s.reshape(4, 3, 2)).reshape(12)

    def terminals_exact(self):
        return 30

    def sample(self, s, rng, B, state):
        """Strict outcome sampling: returns (g estimate, imitation weight increment / B, work)."""
        s3 = s.reshape(4, 3, 2)
        played = (1 - self.eps) * s3 + self.eps / 2
        di = rng.integers(6, size=B)
        deal, obs, act, pay = simulate_deals(played, rng, di)
        g = os_contributions(deal, obs, act, pay, s3, played, np.zeros((4, 3))).mean(0)
        return g.reshape(12, 2), imitation_weights(deal, obs, act, s3, played).reshape(12, 2), B

    def equilibrium(self):
        return K.reference_equilibrium().reshape(12, 2)

    def bias(self, s):
        """beta_K - 3 alpha_J: zero on KP3's equilibrium family (P0 opening bet with K vs with J)."""
        s3 = s.reshape(4, 3, 2)
        return float(s3[0, 2, 1] - 3 * s3[0, 0, 1])


def imitation_weights(deal, obs, act, sigma, played):
    """Per-game imitation weights summed into [4,3,2] and divided by B.
    Decision k of player i at I with action a_k gets  pi_i^sigma(<k) sigma(a_k|I) / (q(<k) q(a_k|I)),
    q the played (exploration-mixed) profile of BOTH players along the realized history (chance is uniform and
    constant, so omitted).  E[increment] = (|H(I)| / 6) pi_i^sigma(I) sigma(I, a) = pi_i^sigma(I) sigma(I, a) / 3."""
    B = len(deal)
    out = np.zeros((4, 3, 2))
    valid = obs >= 0
    seat = np.where(valid, K.OWNER[np.maximum(obs, 0)], 0)
    o, a = np.maximum(obs, 0), np.maximum(act, 0)
    c = deal[np.arange(B)[:, None], seat]
    s = np.where(valid, sigma[o, c, a], 1.)
    q = np.where(valid, played[o, c, a], 1.)
    for k in range(3):
        num, den = np.ones(B), np.ones(B)
        for j in range(k):
            num *= np.where(valid[:, j] & (seat[:, j] == seat[:, k]), s[:, j], 1.)
            den *= q[:, j]
        w = num * s[:, k] / (den * q[:, k])
        v = valid[:, k]
        np.add.at(out, (o[v, k], c[v, k], a[v, k]), w[v])
    return out / B


class Matrix:
    """Simultaneous zero-sum matrix game; seat 0 maximises x^T M y.  Infoset i = seat i."""
    eps = .02

    def __init__(self, name):
        self.name = name
        self.M = GAMES[{'MP': 'pennies', 'RPS*': 'perturbed'}[name]]
        self.n, self.A = 2, self.M.shape[0]

    def exact(self, s):
        return np.stack((self.M @ s[1], -self.M.T @ s[0]))

    def hnc(self, s):
        return .5 * max(0., (self.M @ s[1]).max() - (s[0] @ self.M).min())

    def hnc_independent(self, s):
        # pure-strategy best responses enumerated explicitly (separate code path)
        v0 = max(sum(self.M[i, j] * s[1, j] for j in range(self.A)) for i in range(self.A))
        v1 = max(-sum(s[0, i] * self.M[i, j] for i in range(self.A)) for j in range(self.A))
        return .5 * max(0., v0 + v1)

    def reach(self, s):
        return np.ones(2)

    def terminals_exact(self):
        return self.A * self.A

    def sample(self, s, rng, B, state):
        played = (1 - self.eps) * s + self.eps / self.A
        u = rng.random((2, B))
        a = (u[:, :, None] >= played.cumsum(1)[:, None, :-1]).sum(2)
        r = self.M[a[0], a[1]]
        base = state.setdefault('baseline', np.zeros(2))      # previous batch's mean reward per seat
        g = np.zeros((2, self.A))
        rho = s[np.arange(2)[:, None], a] / played[np.arange(2)[:, None], a]
        for i, ri in ((0, r), (1, -r)):
            g[i] = np.bincount(a[i], weights=(ri - base[i]) * rho[1 - i], minlength=self.A) / (B * played[i])
        state['baseline'] = np.array([r.mean(), -r.mean()])
        imit = np.stack([np.bincount(a[i], weights=rho[i], minlength=self.A) for i in range(2)]) / B
        return g, imit, B

    def equilibrium(self):
        if self.name == 'MP':
            return np.full((2, 2), .5)
        z, gp = np.zeros((2, 3)), np.zeros((2, 3))       # exact optimistic Hedge to machine precision
        for _ in range(200_000):
            g = self.exact(softmax(z)); g -= g.mean(1, keepdims=True)
            z += .5 * (2 * g - gp); gp = g
        return softmax(z)

    def bias(self, s):
        return 0.


def make_game(name):
    return KP3() if name == 'KP3' else Matrix(name)


# ================================================================ representations
class Free(torch.nn.Module):
    def __init__(self, n, A):
        super().__init__()
        self.z = torch.nn.Parameter(torch.zeros(n, A, dtype=torch.float64))

    def forward(self):
        return self.z


class MatrixNNUE(torch.nn.Module):
    """NegamixNNUE policy head for a one-infoset-per-seat matrix game (all parameters trainable)."""

    def __init__(self, A, seed):
        super().__init__()
        from negamix_nnue import NegamixNNUE
        self.A = A
        self.net = NegamixNNUE(2, 1, A, accumulator=256, width=64, joint_input=False).double()
        self.net.initialize(30_000 + seed)
        self.f = SimpleNamespace(indices=torch.tensor([0, 1]), offsets=torch.tensor([0, 1, 2]))
        self.compat = torch.ones((1, 1, 1), dtype=torch.float64)
        self.mask = torch.ones((1, 2, 1), dtype=torch.bool)
        self.legal = torch.ones((1, A), dtype=torch.bool)

    def forward(self):
        out = self.net(self.f, self.compat, self.mask, self.legal, ranges=self.compat.expand(1, 2, 1))
        return out['policy_logits'].reshape(2, self.A)


class KP3NNUE(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        from kp3_fp_neural import NNUEWrap
        self.w = NNUEWrap(seed)

    def forward(self):
        return self.w()


def make_model(game, rep, seed, init_scale=.9):
    torch.manual_seed(seed)
    if rep == 'tabular':
        m = Free(game.n, game.A)
        with torch.no_grad():    # seeded random logits (uniform is an equilibrium of MP; same init for every arm)
            m.z.copy_(torch.from_numpy(np.random.default_rng(30_000 + seed).normal(0., init_scale, (game.n, game.A))))
        return m
    return KP3NNUE(seed) if game.name == 'KP3' else MatrixNNUE(game.A, seed)


def centred(z):
    return z - z.mean(-1, keepdim=True) if torch.is_tensor(z) else z - z.mean(-1, keepdims=True)


def ntk_lambda_max(model):
    """Largest eigenvalue of the centred-logit NTK J_c J_c^T at the current parameters."""
    P = [p for p in model.parameters() if p.requires_grad]
    z = centred(model()).reshape(-1)
    rows = []
    for k in range(len(z)):
        gr = torch.autograd.grad(z[k], P, retain_graph=True, allow_unused=True)
        rows.append(torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for g, p in zip(gr, P)]))
    J = torch.stack(rows).numpy()
    return float(np.linalg.eigvalsh(J @ J.T).max())


# ================================================================ learner
OPS = ('hedge', 'ohedge', 'hedge-dim', 'ohedge-dim', 'mmd')


class Learner:
    def __init__(self, game, rep, op, eta, alpha=.1, gamma=.05, tau=64., seed=0, opt='sgd', imitate=True, init_scale=.9, clip=8.):
        assert op in OPS
        self.game, self.rep, self.op, self.eta, self.alpha, self.gamma, self.tau = game, rep, op, eta, alpha, gamma, tau
        self.clip = clip           # NeuRD logit threshold on the centred logits (part of the bridge, all arms)
        self.model = make_model(game, rep, seed, init_scale)
        self.lam = ntk_lambda_max(self.model)
        self.lr = eta / self.lam
        P = list(self.model.parameters())
        self.opt_name = opt
        self.opt = {'sgd': lambda: torch.optim.SGD(P, lr=self.lr),
                    'adam': lambda: torch.optim.Adam(P),                                 # defaults, lr = 1e-3
                    'adam-b0': lambda: torch.optim.Adam(P, betas=(0., .999)),             # second moment only
                    'sgd-mom': lambda: torch.optim.SGD(P, lr=self.lr * .1, momentum=.9),  # momentum only, same
                                                                                          # steady-state gain
                    'nsgd': lambda: torch.optim.SGD(P, lr=self.lr),                        # normalised, below
                    }[opt]()
        self.magnet = copy.deepcopy(self.model).requires_grad_(False) if op == 'mmd' else None
        self.polyak = copy.deepcopy(self.model).requires_grad_(False)
        self.imitate = imitate
        self.imit = make_model(game, rep, seed) if (imitate and rep != 'tabular') else None
        if self.imit is not None:
            self.imit_opt = torch.optim.Adam(self.imit.parameters(), lr=1e-4)   # imitation v3 (v2: 1e-3 collapsed)
        self.S = np.zeros((game.n, game.A))         # imitation sufficient statistic (sampled play only)
        self.acc = np.zeros((game.n, game.A))       # (a) observer accumulator
        self.g_prev = np.zeros((game.n, game.A))
        self.t = self.fwd = self.bwd = self.steps = 0
        self.max_logit = 0.
        self.ratio, self.cos = [], []

    # ---------------------------------------------------------------- policies
    def _probs(self, model):
        with torch.no_grad():
            return softmax(model().numpy())

    def sigma(self):
        return self._probs(self.model)

    def average(self):
        return K.realization_average(self.acc)

    def deploy_polyak(self):
        return self._probs(self.polyak)

    def deploy_imit(self):
        if self.rep == 'tabular' or self.imit is None:
            return K.realization_average(self.S)
        return self._probs(self.imit)

    # ---------------------------------------------------------------- update
    def update(self, g, imit_inc=None):
        self.t += 1
        t = self.t
        z = self.model(); self.fwd += 1
        zc_np = centred(z.detach().numpy())
        self.max_logit = max(self.max_logit, float(np.abs(zc_np).max()))
        sig = softmax(z.detach().numpy())
        self.acc += t * self.game.reach(sig)[:, None] * sig
        gc = g - g.mean(1, keepdims=True)
        if self.op in ('ohedge', 'ohedge-dim'):
            d = 2 * gc - self.g_prev
        elif self.op == 'mmd':
            with torch.no_grad():
                zm = centred(self.magnet().numpy()); self.fwd += 1
            d = gc - self.alpha * (zc_np - zm)
        else:
            d = gc
        self.g_prev = gc
        if self.clip is not None:   # no push beyond +-clip in the direction of d (not a hard bound under sharing)
            d = np.where(((d > 0) & (zc_np >= self.clip)) | ((d < 0) & (zc_np <= -self.clip)), 0., d)
        if self.op.endswith('-dim'):
            for pg in self.opt.param_groups:
                pg['lr'] = self.lr * (1. + t / self.tau) ** -.5
        loss = -(z * torch.from_numpy(d)).sum()
        self.opt.zero_grad(); loss.backward(); self.bwd += 1
        P = [p for p in self.model.parameters() if p.grad is not None]
        if self.opt_name == 'nsgd':
            nrm = torch.sqrt(sum((p.grad ** 2).sum() for p in P))
            for p in P:
                p.grad /= max(float(nrm), 1e-300)
        track = self.opt_name != 'sgd' and self.t % 4 == 1
        if track:
            before = [p.detach().clone() for p in P]
            intended = torch.cat([(-self.lr * p.grad).reshape(-1) for p in P])
        self.opt.step(); self.steps += 1
        if track:
            real = torch.cat([(p.detach() - b).reshape(-1) for p, b in zip(P, before)])
            if self.opt_name == 'nsgd':
                intended = intended * float(nrm)
            n2 = float((intended ** 2).sum())
            if n2 > 0:
                self.ratio.append(float(real @ intended) / n2)
                self.cos.append(float(real @ intended) / np.sqrt(n2 * float((real ** 2).sum()) + 1e-300))
        with torch.no_grad():
            if self.magnet is not None:
                for pm, p in zip(self.magnet.parameters(), self.model.parameters()):
                    pm += self.gamma * (p - pm)
            for pa, p in zip(self.polyak.parameters(), self.model.parameters()):
                pa += 2. / (t + 1.) * (p - pa)
        if imit_inc is not None:
            self.S += t * imit_inc
            if self.imit is not None:
                self.imit_step()

    def imit_loss(self):
        # infoset-balanced: each infoset's weighted counts normalised by its own total (an infoset-dependent
        # constant reweighting of the sampled stream; per-infoset CE minimiser unchanged, so contracts A/B/C hold).
        # Imitation recipe v2/v3; v1 normalised by the global total and stalled at ~150 m on the KP3 NNUE (archived).
        tot = self.S.sum(1, keepdims=True)
        if not (tot > 0).any():
            return None
        W = torch.from_numpy(np.where(tot > 0, self.S / np.where(tot > 0, tot, 1.), 0.) / self.game.n)
        return -(W * torch.log_softmax(self.imit(), -1)).sum()

    def imit_step(self, n=1):
        for _ in range(n):
            loss = self.imit_loss()
            if loss is None:
                return
            self.imit_opt.zero_grad(); loss.backward(); self.imit_opt.step()
            self.fwd += 1; self.bwd += 1; self.steps += 1

    def warm_start(self, sigma_eq, steps=4000):
        """Start from a certified equilibrium: free logits set exactly to the centred log-probabilities clipped to
        +-8; networks fitted by cross entropy to the same clipped policy (Adam 1e-3; an MSE fit on the centred
        logits stalls at 250 m on the KP3 NNUE).  Magnet, Polyak and imitation networks copied.  Returns the
        independent exploitability of the start (checked by the caller against the variance reference)."""
        T = torch.from_numpy(np.clip(centred(np.log(np.clip(sigma_eq, np.exp(-16.), 1.))), -8., 8.))
        if self.rep == 'tabular':
            with torch.no_grad():
                self.model.z.copy_(T)
        else:
            P = torch.from_numpy(softmax(T.numpy()))
            opt = torch.optim.Adam(self.model.parameters(), lr=1e-3)
            for _ in range(steps):
                loss = -(P * torch.log_softmax(self.model(), -1)).sum()
                opt.zero_grad(); loss.backward(); opt.step()
        for m in (self.magnet, self.polyak, self.imit):
            if m is not None:
                m.load_state_dict(self.model.state_dict())
        self.lam = ntk_lambda_max(self.model)        # lr kept from initialisation (one factor)
        return self.game.hnc_independent(self.sigma())

    def counts(self):
        return dict(forward=self.fwd, backward=self.bwd, steps=self.steps)

    def artefact(self):
        """Serialised deployables (bytes)."""
        buf = io.BytesIO()
        d = dict(current=self.model.state_dict(), polyak=self.polyak.state_dict(), S=torch.from_numpy(self.S))
        if self.imit is not None:
            d['imit'] = self.imit.state_dict()
        torch.save(d, buf)
        return buf.getvalue()


def evaluate_artefact(blob, game, rep, seed):
    """Reload the saved artefact into fresh models and score each deployable with the independent best response."""
    d = torch.load(io.BytesIO(blob), weights_only=False)
    out = {}
    for k in ('current', 'polyak', 'imit'):
        if k not in d:
            continue
        m = make_model(game, rep, seed + 999)          # different init: the state dict must carry everything
        m.load_state_dict(d[k])
        with torch.no_grad():
            out[k] = game.hnc_independent(softmax(m().numpy()))
    if 'imit' not in d:
        out['imit'] = game.hnc_independent(K.realization_average(d['S'].numpy()))
    return out


# ================================================================ runner and metrics
def run(L, signal, B=1, budget_games=None, iters=None, seed=0, checkpoints=1024, final_imit_steps=2000):
    """signal: 'exact' (diagnostic, outside (0,0)) or 'sampled' (strict outcome sampling, (0,0)).
    Common random numbers: the sampling stream depends on (seed, game) only, identical across arms at equal B."""
    g = L.game
    rng = np.random.default_rng(1_000_003 * seed + 17)
    if iters is None:
        iters = max(1, budget_games // B)
    every = max(1, iters // checkpoints)
    keys = ('iter', 'games', 'terminals', 'seconds', 'current', 'average', 'polyak', 'imit', 'forward', 'backward',
            'steps', 'max_logit', 'bias', 'bias_avg')
    rec = {k: [] for k in keys}
    state, games, terms, sec = {}, 0, 0, 0.
    for t in range(1, iters + 1):
        t0 = time.perf_counter()
        s = L.sigma()
        if signal == 'exact':
            L.update(g.exact(s)); terms += g.terminals_exact()
        else:
            est, imit, n = g.sample(s, rng, B, state)
            L.update(est, imit); games += n; terms += n
        sec += time.perf_counter() - t0
        if t % every == 0 or t == iters:
            c = L.counts()
            cur, avg = L.sigma(), L.average()
            row = dict(iter=t, games=games, terminals=terms, seconds=sec, current=g.hnc(cur), average=g.hnc(avg),
                       polyak=g.hnc(L.deploy_polyak()), imit=g.hnc(L.deploy_imit()) if signal == 'sampled' else np.nan,
                       max_logit=L.max_logit, bias=g.bias(cur), bias_avg=g.bias(avg), **c)
            for k in keys:
                rec[k].append(row[k])
    t0 = time.perf_counter()
    if signal == 'sampled' and L.imit is not None and final_imit_steps:
        L.imit_step(final_imit_steps)          # final fit of the imitation network on the stored statistic
    final_fit = time.perf_counter() - t0
    tr = {k: np.array(v, dtype=float) for k, v in rec.items()}
    tr['final_imit_fit_seconds'] = final_fit
    return tr


def crossings(vals, x, thresholds, window=32):
    out = {}
    vals = np.asarray(vals)
    for th in thresholds:
        below = vals < th
        first = int(np.argmax(below)) if below.any() else None
        sus, runlen = None, 0
        for i, b in enumerate(below):
            runlen = runlen + 1 if b else 0
            if runlen >= window:
                sus = i - window + 1
                break
        out[f'{th:g}'] = dict(first=None if first is None else float(x[first]),
                              sustained=None if sus is None else float(x[sus]))
    return out


def summarise(tr, game_name, which=('current', 'average', 'polyak', 'imit')):
    th = THRESHOLDS + (VAR_REF[game_name],)
    out = dict(iterations=int(tr['iter'][-1]), games=int(tr['games'][-1]), terminals=int(tr['terminals'][-1]),
               seconds=float(tr['seconds'][-1]), forward=int(tr['forward'][-1]), backward=int(tr['backward'][-1]),
               steps=int(tr['steps'][-1]), max_logit=float(tr['max_logit'][-1]),
               checkpoint_spacing_iters=int(tr['iter'][0]), checkpoints=len(tr['iter']))
    for w in which:
        v = tr[w]
        if np.all(np.isnan(v)):
            continue
        out[w] = dict(final=float(v[-1]), tail32_max=float(v[-32:].max()), peak=float(v.max()),
                      peak_iter=int(tr['iter'][int(v.argmax())]),
                      cross={u: crossings(v, tr[u], th) for u in ('iter', 'games', 'seconds')})
    return out
