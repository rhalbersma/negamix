"""Structural benchmarks for recursive strategic search. SPDX-License-Identifier: BSL-1.0."""

import unittest

import numpy as np

from generic_leduc_games import load_game, GAMES_ORDER
from generic_neural_tree import Node, compile_tree, evaluate, forward, best_responses, policy
from generic_neural_cfr import advance, export_limits, features, fit, initial
from generic_negamix import (FrozenReadout, search, cached_profile, certify, compressed_certificate, evaluate_reply,
                             prefix, proposal, recurse, response_map)


def options(*nodes):
    return tuple((1.,node) for node in nodes)


def perfect():
    low, high, alt = Node(-1,payoff=-2.),Node(-1,payoff=3.),Node(-1,payoff=1.)
    # The outcome subtree is shared by the adapter. Information sets remain
    # distinct at its two occurrences because full path recall is observable.
    fork = options(high,alt)
    left=Node(1,options(low,Node(0,fork,info='l2',observation=3)),info='left',observation=1)
    right=Node(1,options(Node(0,fork,info='r2',observation=4),alt),info='right',observation=2)
    root=Node(0,options(left,right),info='root',observation=0)
    return root, compile_tree(root,np.eye(5),1.)


def signaling():
    """Private state, public signal, then a pooled decision across types."""
    def signal(kind):
        replies=[]
        for signal in range(2):
            outcomes=options(*[Node(-1,payoff=(1. if guess!=kind else -1.)-.2*(signal!=kind))
                               for guess in range(2)])
            replies.append(Node(1,outcomes,info=('reply',signal),observation=1+signal))
        return Node(0,options(*replies),info=('type',kind),observation=0,channel=kind)
    return compile_tree(Node(-2,((.35,signal(0)),(.65,signal(1)))),np.eye(3),1.)


class SearchTest(unittest.TestCase):
    def test_negamax(self):
        root,game=perfect()
        def ordinary(node, seat):
            if node.actor<0:
                return (1-2*seat)*node.payoff
            values=[ordinary(child,node.actor) for _,child in node.edges]
            best=max(values)
            return best if node.actor==seat else -best
        p=policy(np.zeros((len(game.counts),game.data[-1])),game.counts)
        for d in (0,1,2,None):
            layout=prefix(game,d)
            result=proposal(game,layout,p,cached_profile(game,p),1,'cfr+',False)[0]
            self.assertEqual(len(layout.live)==0,d==0)
            if d==0:
                np.testing.assert_array_equal(result,p)
            if d is None:
                _,v=evaluate(result,forward(result,game.data),game.data,0)
                self.assertEqual(v,ordinary(root,0))
                self.assertEqual(v,1.)

    def test_split_retreat(self):
        # The same opponent info occurs at depths 1 and 2. A depth-two
        # cutoff retreats to one and never splits this decision.
        def reply():
            return Node(1,options(Node(-1,payoff=1.),Node(-1,payoff=-1.)),
                        info='hidden',observation=1)
        extra=Node(0,options(reply()),info='extra',observation=2)
        root=Node(0,options(reply(),extra),info='root',observation=0)
        tree=compile_tree(root,np.eye(3),1.)
        self.assertEqual(prefix(tree,2).depth,1)

    def test_canonical_full_updates(self):
        for name in GAMES_ORDER:
            game=load_game(name)
            design=np.zeros((1,1))
            for discounted,method in ((False,'cfr+'),(True,'dcfr')):
                state,avg=initial(game,False,design,design,42,name in GAMES_ORDER[:3])
                p=policy(state,game.counts)
                layout=prefix(game,None)
                out,blend,_=proposal(game,layout,p,cached_profile(game,p),12,method,True,state)
                r,a,*_=advance(state,avg,game.data,game.groups,design,design,False,0,12,
                               discounted,1.5,.5,2 if discounted else 1,42,0,0.,2e-13)
                np.testing.assert_allclose(out,policy(r,game.counts),atol=2e-11)
                avg_ref=policy(a,game.counts)
                if name in ('kuhn','leduc'):
                    blend[a.sum(axis=1)==0]=avg_ref[a.sum(axis=1)==0]
                np.testing.assert_allclose(blend,avg_ref,atol=2e-11)

    def test_compressed_certificate(self):
        for game in [load_game(g) for g in GAMES_ORDER]+[signaling()]:
            rng=np.random.default_rng(42)
            blueprint=policy(rng.random((len(game.counts),game.data[-1])),game.counts)
            for d in (1,2,None):
                layout=prefix(game,d)
                refined=blueprint.copy()
                refined[layout.live]=policy(rng.random(refined.shape),game.counts)[layout.live]
                original=best_responses(blueprint,game.data)
                obs=best_responses(refined,game.data)
                np.testing.assert_allclose(recurse(game.data,layout.nodes,layout.kinds,blueprint,
                                      cached_profile(game,blueprint),0,False,np.empty(0,dtype=np.int64))[1][0],
                                      evaluate(blueprint,forward(blueprint,game.data),game.data,0)[1],
                                      atol=2e-15)
                for hero in (0,1):
                    model=response_map(game,layout,blueprint,hero)
                    for p,expected in ((blueprint,original),(refined,obs)):
                        value=evaluate_reply(game,model,p)[0]
                        np.testing.assert_allclose(value,expected[1-hero],atol=2e-14)
                    only,_,_,_,_=certify(game,model,blueprint,refined)
                    final=best_responses(only,game.data)
                    self.assertLessEqual(final[1-hero],original[1-hero]+2e-14)
                    np.testing.assert_allclose(final[hero],original[hero],atol=2e-14)
                    safe,*_=compressed_certificate(game,model,blueprint,refined,1e-4)
                    self.assertTrue(not safe or obs[1-hero]<=original[1-hero]+2e-14)


    def test_network_search_and_stale_suffix(self):
        game=signaling()
        w,b,design,inverse,_=features(game.observations,42)
        target=np.array([[.4,.6],[.6,.4],[.3,.7],[.7,.3]])
        head=fit(target,game.groups,design,inverse,4)[0]
        network=FrozenReadout(w,b,head,export_limits(game,design,head,guard=2e-13)[0])
        p=network.profile(game)
        np.testing.assert_allclose(search(game,network,0,information_set=2),p[2,:2],atol=2e-15)
        result=search(game,network,2,16)
        np.testing.assert_array_less(best_responses(result.deployed,game.data)-2e-14,
                                     best_responses(p,game.data))
        layout=prefix(game,1)
        m=response_map(game,layout,p,1)
        bad=p.copy()
        bad[m.frozen_rows]=[1.,0.]
        with self.assertRaisesRegex(ValueError,'expired continuation'):
            certify(game,m,p,bad)

    def test_intersection_matches_binary(self):
        game=load_game('rps')
        p=np.array([[.34419881,.31787088,.33793031],[.32944698,.33208498,.33846804]])
        candidate=p.copy()
        candidate[0]=[.983559267,.000554239,.015886494]
        layout=prefix(game,1)
        m=response_map(game,layout,p,0)
        binary=certify(game,m,p,candidate)
        geometric=certify(game,m,p,candidate,intersect=True)
        self.assertLessEqual(geometric[-1],binary[-1]+1e-10)
        self.assertLess(geometric[2],binary[2])


    def test_perfect_information_off_path_tie(self):
        opponent=Node(1,options(Node(-1,payoff=0.),Node(-1,payoff=-1.)),
                      info='right',observation=1)
        root=Node(0,options(opponent,Node(-1,payoff=0.)),info='root',observation=0)
        game=compile_tree(root,np.eye(2),1.)
        p=np.array([[0.,1.],[1.,0.]])
        layout=prefix(game,1)
        raw=proposal(game,layout,p,cached_profile(game,p),1,'cfr+',True)[0]
        self.assertAlmostEqual(best_responses(raw,game.data).sum(),1.)
        selected=certify(game,response_map(game,layout,p,0),p,raw)[0]
        np.testing.assert_array_equal(selected,p)


    def test_contiguous_builders(self):
        for game in [load_game(g) for g in GAMES_ORDER]+[signaling(),perfect()[1]]:
            p=policy(np.random.default_rng(42).random((len(game.counts),game.data[-1])),game.counts)
            for depth in (0,1,2,4,None):
                a,b=(prefix(game,depth,fast=fast) for fast in (False,True))
                for name in ('nodes','kinds','live','events','cut','depth','perfect'):
                    np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                for hero in (0,1):
                    x,y=(response_map(game,a,p,hero,fast=fast) for fast in (False,True))
                    self.assertEqual((x.payoff-y.payoff).nnz,0)
                    self.assertEqual(x.version,y.version)


if __name__ == '__main__':
    unittest.main()
