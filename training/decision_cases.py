"""Deterministic frozen and rare-error benchmark starts. SPDX-License-Identifier: BSL-1.0."""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from generic_leduc_games import load_game, GAMES_ORDER
from generic_neural_cfr import features, readout
from generic_neural_tree import Node, compile_tree, policy
from negamix_scaling_games import RankLeduc, explicit_reference
from root_observability import Product

BLUNDER=1e-3  # hand-scale loss threshold in each game's payoff units
TARGET=1e-5


def frozen(game,name,seed,kind):
    source=Path('results/generic-neural-ladder')/f'{name}-checkpoints.zip'
    with ZipFile(source) as archive:
        raw=archive.read(f'{name}-cfr+-neural-s{seed}.npz')
    with np.load(BytesIO(raw),allow_pickle=False) as cp:
        w,b,f,_,_=features(game.observations,seed)
        np.testing.assert_array_equal(cp['w'],w)
        np.testing.assert_array_equal(cp['b'],b)
        return readout(game,cp['average' if kind=='average' else 'regret'],f,True,2e-13)


def rare_game(mass, common_p=.5, severe=1., delay=0):
    def public_game(private):
        payoff=np.array([[1.,-1.],[-1.,1.]]) if not private else np.array(
            [[0.,0.],[-severe,-severe]])
        return Node(0,tuple((1.,Node(1,tuple((1.,Node(-1,payoff=v))
                         for v in vector),info='column',observation=1))
                         for vector in payoff),info=(0,private),observation=0,channel=private)
    root=Node(-2,((1-mass,public_game(0)),(mass,public_game(1))))
    for _ in range(delay):
        root=Node(-2,((1.,root),))
    g=compile_tree(root,np.eye(2),1.)
    p=np.full((len(g.counts),2),.5)
    rare=np.flatnonzero(g.groups[:,1]==1)[0]
    p[rare]=[.02,.98]
    p[0]=[common_p,1-common_p]
    return g,p


def cases(include_controls=True):
    for name in GAMES_ORDER:
        g=load_game(name)
        for seed in (0,42,43):
            for kind in ('current','average'):
                yield name,seed,kind,g,frozen(g,name,seed,kind)
    if include_controls:
        for i,mass in enumerate((.0005,.002,.01)):
            g,p=rare_game(mass)
            yield f'rare-{i}',42,'rare-severe',g,p
        g,p=rare_game(.002,delay=4)
        yield 'rare-deep',42,'rare-severe',g,p
        for label,spec in (('product-separable',Product(epsilon=.003,types=3)),
                           ('product-coupled',Product(epsilon=.003,coupling=.05)),
                           
                           ('product-binary',Product(root_actions=2,tail_actions=2))):
            g=spec.game()
            p=policy(np.random.default_rng(42).uniform(.3,1.,(len(g.counts),g.data[-1])),g.counts)
            yield label,42,'constructed',g,p
        for n in (4,5):
            g=explicit_reference(RankLeduc(n,2))
            p=policy(np.random.default_rng(42).uniform(.3,1.,(len(g.counts),g.data[-1])),g.counts)
            yield f'leduc-r{n}',42,'constructed',g,p
