"""Independent composition regressions. SPDX-License-Identifier: BSL-1.0."""

from fractions import Fraction
import unittest

import numpy as np

from generic_leduc_games import load_game, GAMES_ORDER
from generic_neural_tree import Node, compile_tree, best_responses, policy
from negamix_boundary import PublicForests, local_map, realization, response
from negamix_commitment import cone_witness, message, reuse_witness, scout, pruned_bound, witness
from negamix_nested import NestedSearch
from run_generic_negamix import assumptions
from test_generic_negamix import options, signaling, perfect


def changing_reach():
    def private(kind):
        child=Node(0,options(Node(-1,payoff=0.),Node(-1,payoff=2.*kind-1.)),
                   info=('child',kind),observation=1,channel=kind)
        return Node(0,options(child,Node(-1,payoff=0.)),info=('root',kind),
                    observation=0,channel=kind)
    return compile_tree(Node(-2,((.5,private(0)),(.5,private(1)))),np.eye(2),1.)


def conflicting_entries():
    def private(kind):
        child=Node(0,options(Node(-1,payoff=0.),Node(-1,payoff=3.*kind-1.)),
                   info='child',observation=1)
        return Node(1,options(child,Node(-1,payoff=0.)),info=('entry',kind),
                    observation=0,channel=kind)
    return compile_tree(Node(-2,((.5,private(0)),(.5,private(1)))),np.eye(2),1.)


def scout_tie():
    def reply(gain):
        return Node(1,options(Node(-1,payoff=gain),Node(-1,payoff=0.)),
                    info='guess',observation=1)
    child=Node(0,options(reply(0.),reply(1.)),info='candidate',observation=0)
    return compile_tree(Node(-2,((.5,child),(.5,Node(-1,payoff=0.)))),np.eye(2),1.)


def disjoint_siblings():
    def branch(h):
        def type_view(utility):
            return Node(0,options(Node(-1,payoff=0.),Node(-1,payoff=utility)),
                        info=h,observation=h)
        return Node(-2,((.5,type_view(1.)),(.5,type_view(2.))))
    return compile_tree(Node(-2,((.5,branch(0)),(.5,branch(1)))),np.eye(2),1.)


def identify(game,observation,channel):
    return int(np.flatnonzero(np.all(game.groups==[observation,channel],axis=1))[0])


def uniform(game):
    return policy(np.zeros((len(game.counts),game.data[-1])),game.counts)


class CompositionTest(unittest.TestCase):
    def assert_safe(self,game,old,new,tol=3e-13):
        np.testing.assert_array_less(best_responses(new,game.data)-tol,
                                     best_responses(old,game.data))

    def test_exact_counterexample_for_changed_reach(self):
        game=changing_reach()
        p=uniform(game)
        roots=[identify(game,0,k) for k in (0,1)]
        rows=[identify(game,1,k) for k in (0,1)]
        p[roots]=[[.25,.75],[.75,.25]]
        p[rows]=[1.,0.]
        s=NestedSearch(game,p)
        region=s.public.forest(1)
        old,model,*_=s.inherit(region,1,0)
        q=p.copy()
        q[rows]=[0.,1.]
        self.assertFalse(cone_witness(s.public,model,q,model,p))
        saved,stats=s.replace(region,1,0,q,old)
        self.assertEqual(stats['positive_step'],1.)
        self.assertEqual(Fraction(stats['certified'][0]),Fraction(-1,4))
        v=s.incumbent.copy()
        v[roots]=[[.75,.25],[.25,.75]]
        self.assertEqual(Fraction(best_responses(v,game.data)[1]),Fraction(1,4))
        s.incumbent=v
        new,still,hit,invalid,_=s.inherit(region,1,0)
        self.assertTrue(hit and not invalid and model is still)
        with self.assertRaisesRegex(ValueError,'stale incoming reach'):
            reuse_witness(s.public,still,v,v,old,saved)
        with self.assertRaisesRegex(ValueError,'stale certificate'):
            reuse_witness(s.public,still,v,v,new,saved)
        better=v.copy()
        better[rows]=[1.,0.]
        s.replace(region,1,0,better,new)
        self.assertEqual(best_responses(s.incumbent,game.data)[1],0.)

    def test_sum_is_not_an_entry_certificate(self):
        game=conflicting_entries()
        p=uniform(game)
        row=identify(game,1,0)
        p[row]=[1.,0.]
        q=p.copy()
        q[row]=[0.,1.]
        s=NestedSearch(game,p)
        forest=s.public.forest(1)
        bounds,m,*_=s.inherit(forest,1,0)
        candidate=response(s.public,m,realization(s.public,m,q,bounds.reach))[0]
        self.assertEqual(list(map(Fraction,candidate)),[Fraction(1,2),Fraction(-1)])
        self.assertEqual(Fraction(best_responses(q,game.data)[1]),Fraction(1,2))
        s.replace(forest,1,0,q)
        np.testing.assert_array_equal(s.incumbent,p)

    def test_changed_cap_and_suffix_and_zero_activation(self):
        game=changing_reach()
        p=uniform(game)
        p[identify(game,0,0)]=[0.,1.]
        s=NestedSearch(game,p)
        f=s.public.forest(1)
        original,m,*_=s.inherit(f,1,0)
        recorded=witness(m,p,original,original.caps)
        np.testing.assert_array_equal(reuse_witness(s.public,m,p,p,original,recorded),
                                      original.caps)
        changed=message(m,original.reach,original.caps+1.)
        with self.assertRaisesRegex(ValueError,'stale certificate'):
            reuse_witness(s.public,m,p,p,changed,recorded)
        q=p.copy()
        q[identify(game,0,0)]=[1.,0.]
        s.incumbent=q
        newer,_,hit,invalid,_=s.inherit(f,1,0)
        self.assertTrue(hit and not invalid and np.sum(newer.reach==0.)==0)
        with self.assertRaisesRegex(ValueError,'stale incoming reach'):
            s.replace(f,1,0,q,original)
        root=s.public.forest(0)
        before,older,*_=s.inherit(root,1,0)
        s.incumbent[identify(game,1,1)]=[0.,1.]
        _,model,hit,invalid,_=s.inherit(root,1,0)
        self.assertTrue(not hit and invalid)
        with self.assertRaisesRegex(ValueError,'stale continuation map'):
            reuse_witness(s.public,older,s.incumbent,s.incumbent,before,
                          witness(older,p,before,before.caps))

    def test_siblings_compose_and_optimizer_resets(self):
        game=disjoint_siblings()
        p=uniform(game)
        one=NestedSearch(game,p)
        two=NestedSearch(game,p)
        named=one.public.forest(-1)
        children=one.public.successors(named)
        self.assertEqual(len(children),2)
        for f in children:
            one.run(1,4,root=f.observation,nested=False)
        for f in reversed(children):
            two.run(1,4,root=f.observation,nested=False)
        np.testing.assert_array_equal(one.incumbent,two.incumbent)
        self.assert_safe(game,p,one.incumbent)
        self.assertFalse(np.array_equal(one.incumbent,p))
        game=signaling()
        x=NestedSearch(game,uniform(game))
        region=x.public.forest(1)
        x.generator(region,1,2)
        _,again=x.generator(region,1,3)
        self.assertEqual(again['iteration_start'],2)
        x.incumbent[identify(x.game,0,1)]=[1.,0.]
        _,reset=x.generator(region,1,1)
        self.assertTrue(reset['reset'] and reset['iteration_start']==0)

    def test_scout_and_inconclusive_research(self):
        game=conflicting_entries()
        p=uniform(game)
        s=NestedSearch(game,p,scouting=True)
        f=s.public.forest(1)
        b,m,*_=s.inherit(f,1,0)
        x=realization(s.public,m,p,b.reach)
        self.assertEqual(scout(s.public,m,x,b.caps+2.,None,pruned_bound(m,1.))[0],'accept')
        self.assertEqual(scout(s.public,m,x,b.caps-2.,None,pruned_bound(m,1.))[0],'reject')
        self.assertEqual(scout(s.public,m,x,b.caps,None,pruned_bound(m,1.))[0],'unknown')
        # The candidate improves against a fixed opponent but leaves the
        # unrestricted security value unchanged. Its scout is inconclusive.
        game=scout_tie()
        p=uniform(game)
        s=NestedSearch(game,p,scouting=True)
        q=s.run(1,8,selective=True)
        self.assertTrue(any(r.get('research') for r in s.log))
        self.assert_safe(game,p,q)

    def test_root_map_and_nash_nested(self):
        for name in GAMES_ORDER:
            game=load_game(name)
            old=uniform(game)
            public=PublicForests(game)
            root=public.forest(-1)
            for d in (1,2,None):
                _,_,_,infos=public.prefix(root,d)
                for hero in (0,1):
                    model=local_map(public,root,infos,old,hero)
                    x=realization(public,model,old,np.ones(1))
                    np.testing.assert_allclose(response(public,model,x)[0].sum(),
                                               best_responses(old,game.data)[1-hero],atol=1e-14)
            for tag,p in assumptions(game,name):
                for algo in ('cfr+','dcfr'):
                    s=NestedSearch(game,p,optimizer=algo)
                    before=best_responses(p,game.data)
                    after=s.run(2,4)
                    self.assert_safe(game,p,after)
                    self.assertLess(best_responses(after,game.data).sum(),2e-12)
                    s.run(1,2)
                    self.assert_safe(game,after,s.incumbent)
                    self.assertLess(best_responses(s.incumbent,game.data).sum(),2e-12)

    def test_pr26_leduc_reference(self):
        from strategic_acceleration import GameChart
        from standard_leduc_resolve import Resolver

        game=load_game('leduc')
        n=NestedSearch(game,uniform(game))
        chart=GameChart('leduc',include_face=False)
        reference=Resolver(chart)
        fixed=np.zeros_like(chart.neutral_tree)
        for i,(g,r) in enumerate(game.groups):
            fixed[chart.game.ids[g],r,:game.data[-1]]=n.incumbent[i]
        for hero in (0,1):
            for obs,h in enumerate(chart.game.ids):
                forest=n.public.forest(obs)
                b,m,*_=n.inherit(forest,1,hero)
                expected=reference.boundary(fixed,h,hero).cap/2.
                keys=m.opponent_keys[:,0]
                if keys[0]<0:
                    expected=np.array([expected.sum()])
                else:
                    expected=expected[game.groups[keys,1]]
                np.testing.assert_allclose(b.caps,expected,atol=2e-14)


    def test_child_then_ancestor_then_child(self):
        game=changing_reach()
        p=uniform(game)
        roots=[identify(game,0,k) for k in (0,1)]
        rows=[identify(game,1,k) for k in (0,1)]
        p[roots]=[[.25,.75],[.75,.25]]
        p[rows]=[1.,0.]
        s=NestedSearch(game,p)
        child,parent=(s.public.forest(i) for i in (1,0))
        c=p.copy()
        c[rows]=[0.,1.]
        saved,_=s.replace(child,1,0,c)
        after_child=s.incumbent.copy()
        parent_move=after_child.copy()
        parent_move[roots]=[[0.,1.],[1.,0.]]
        s.replace(parent,1,0,parent_move)
        self.assert_safe(game,after_child,s.incumbent)
        b,m,hit,invalid,_=s.inherit(child,1,0)
        self.assertTrue(hit and not invalid)
        with self.assertRaisesRegex(ValueError,'stale certificate'):
            reuse_witness(s.public,m,s.incumbent,s.incumbent,b,saved)
        after_parent=s.incumbent.copy()
        s.run(1,4,root=1)
        self.assert_safe(game,after_parent,s.incumbent)

    def test_true_negamax_specialization(self):
        from generic_negamix import cached_profile, prefix, proposal
        game=perfect()[1]
        p=uniform(game)
        s=NestedSearch(game,p)
        result,stat=s.generator(s.public.forest(-1),None,10)
        ordinary=proposal(game,prefix(game,None),p,cached_profile(game,p),1,'cfr+',True)[0]
        np.testing.assert_array_equal(result,ordinary)
        self.assertEqual(stat['prefix_passes'],1)


    def test_refuse_nonclosed_observation(self):
        def opponent():
            return Node(1,options(Node(-1,payoff=1.),Node(-1,payoff=-1.)),
                        info='pooled',observation=2)
        left=Node(0,options(opponent()),info='left',observation=1)
        root=Node(0,options(left,opponent()),info='root',observation=0)
        game=compile_tree(root,np.eye(3),1.)
        with self.assertRaisesRegex(ValueError,'not closed'):
            PublicForests(game).forest(1)


if __name__=='__main__':
    unittest.main()
