"""Synthetic games exposing nested-composition phenomena. SPDX-License-Identifier: BSL-1.0.

Every fixture is generic: two players, explicit chance, perfect recall, and
information sets defined by what each player observes. Payoffs are stored in
seat-0 utility, as in generic_neural_tree.
"""

import numpy as np

from generic_neural_tree import Node, compile_tree


def options(*nodes):
    return tuple((1., n) for n in nodes)


class _Ids:
    def __init__(self):
        self.ids = {}

    def __call__(self, key):
        return self.ids.setdefault(key, len(self.ids))


def aggregate_counterexample():
    """Opponent chooses L/R; hero then acts without observing it.

    The hero's child region has two opponent entry sequences. Replacing X by Y
    lowers their sum (3 -> 2.5) but raises the L component above the opponent's
    current best response (2), so the global best response rises to 2.5.
    """
    def hero(opp_l):
        x, y = (1., 2.5) if opp_l else (2., 0.)
        return Node(0, options(Node(-1, payoff=-x), Node(-1, payoff=-y)), info='h', observation=1)
    root = Node(1, options(hero(True), hero(False)), info='o', observation=0)
    return compile_tree(root, np.eye(2), 1.)


def guessing_counterexample(cost=.95):
    """Hero type t (1/2 each) chooses Continue/Stop, then signals A/B; opponent guesses t.

    The opponent earns 1 for a correct guess and pays `cost` after signal B.
    Separating play beats pooling at reach (0.1, 1) but loses at reach (1, 0.1).
    """
    def signal(t):
        replies = []
        for s, penalty in ((0, 0.), (1, cost)):
            guesses = [Node(-1, payoff=-((1. if g == t else 0.) - penalty)) for g in range(2)]
            replies.append(Node(1, options(*guesses), info=('guess', s), observation=2+s))
        return Node(0, options(*replies), info=('signal', t), observation=1, channel=t)

    def enter(t):
        return Node(0, options(Node(-1, payoff=0.), signal(t)), info=('enter', t),
                    observation=0, channel=t)
    root = Node(-2, ((.5, enter(0)), (.5, enter(1))))
    return compile_tree(root, np.eye(4), 1.)


def sibling_counterexample():
    """Opponent L leads by chance to two disjoint hero subgames sharing one entry sequence."""
    def kid(name, obs):
        return Node(0, options(Node(-1, payoff=-1.), Node(-1, payoff=-5.)), info=name,
                    observation=obs)
    left = Node(-2, ((.5, kid('k1', 1)), (.5, kid('k2', 2))))
    root = Node(1, options(left, Node(-1, payoff=-3.)), info='o', observation=0)
    return compile_tree(root, np.eye(3), 1.)


def random_game(seed, types=2, depth=3, branching=(2, 3), hidden=0., reveal=.3,
                chance_root=True):
    """Random two-player game with private types, public chance and optional hidden actions.

    A public "shape" tree is drawn once. Hidden actions copy one subtree shape
    under every action so that the uninformed player's views stay consistent.
    Information sets are (player, observed event sequence, own type).
    """
    rng = np.random.default_rng(seed)
    obs = _Ids()

    def shape(level):
        if level >= depth or (level > 0 and rng.random() < .15):
            return ('terminal',)
        if level > 0 and rng.random() < reveal:
            k = int(rng.integers(2, 4))
            probs = rng.random(k) + .2
            probs = probs/probs.sum()
            probs[-1] = 1. - probs[:-1].sum()
            return ('chance', probs, [shape(level+1) for _ in range(k)])
        actor = int(rng.integers(0, 2))
        k = int(rng.integers(branching[0], branching[1]+1))
        if rng.random() < hidden:
            sub = shape(level+1)
            return ('act', actor, True, [sub]*k)
        return ('act', actor, False, [shape(level+1) for _ in range(k)])

    root_shape = shape(0)
    payoffs = {}

    def payoff(path, t0, t1):
        key = (path, t0, t1)
        if key not in payoffs:
            payoffs[key] = float(np.round(rng.normal()*2, 3))
        return payoffs[key]

    def build(s, path, views, t):
        if s[0] == 'terminal':
            return Node(-1, payoff=payoff(path, *t))
        if s[0] == 'chance':
            return Node(-2, tuple((float(pr), build(c, path+(('c', j),),
                                                    tuple(v+(('c', j),) for v in views), t))
                                  for j, (pr, c) in enumerate(zip(s[1], s[2]))))
        _, actor, secret, kids = s
        edges = []
        for a, c in enumerate(kids):
            seen = list(views)
            seen[actor] = views[actor] + (('a', actor, a),)
            seen[1-actor] = views[1-actor] + ((('h', actor),) if secret else (('a', actor, a),))
            edges.append((1., build(c, path+(('a', a),), tuple(seen), t)))
        view = (actor, views[actor])
        return Node(actor, tuple(edges), info=(view, t[actor]), observation=obs(view),
                    channel=t[actor])

    deals = [(a, b) for a in range(types) for b in range(types)]
    w = rng.random(len(deals)) + .3
    w = w/w.sum()
    w[-1] = 1. - w[:-1].sum()
    if not chance_root:
        root = build(root_shape, (), ((), ()), (0, 0))
    else:
        root = Node(-2, tuple((float(pr), build(root_shape, (), ((), ()), d))
                              for pr, d in zip(w, deals)))
    if root.actor == -1:
        return random_game(seed+10_000, types, depth, branching, hidden, reveal, chance_root)
    observations = np.eye(max(1, len(obs.ids)))
    return compile_tree(root, observations, 1.)


def random_perfect(seed, depth=4):
    """Perfect-information random game (no private types or hidden actions)."""
    return random_game(seed, types=1, depth=depth, hidden=0., reveal=.2, chance_root=False)
