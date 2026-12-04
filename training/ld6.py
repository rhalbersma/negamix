"""Perfect-recall six-sided Liar Die (LD6) adapters. SPDX-License-Identifier: BSL-1.0.

Rules: docs/ld6-perfect-recall.md (Neller and Lanctot 2013, sections 5.1.2
and 5.3). Player 0 starts. Each claimant rolls a private fair die and claims a
number strictly above the previous claim (lower bound 0). The responder doubts
(action slot 0) or accepts (slot 1, absent after claim 6). A doubt ends the
game: the claimant wins iff the most recent roll is at least the claim. An
accept makes the responder the claimant, who rolls a new private die.

Public state: the tuple of public actions, claims as 1..6 and an accept as 0,
so (3, 0, 5) means claim 3, accept, claim 5. Its length parity is the decision
phase (even: claim, odd: respond) and its even positions are the claim tuple.
The observation index is the position of the public state in the depth-first
enumeration ``PUBLIC`` (95 decision states). The private channel is the base-6
index of the acting seat's complete own roll tuple, among the 6**m tuples of
its length m; m is implied by the public state. Claim slot a announces
previous claim + 1 + a. Forced decisions are one-action information sets.
"""

import numpy as np
from itertools import product

from generic_neural_tree import Node, compile_tree
from negamix_implicit import ImplicitGame
from negamix_rules import State


FACES = 6
ACCEPT = 0
ROLL = 1. / FACES


def public_states(faces=FACES, fixed_deal=False):
    """Every public decision state in depth-first, action-slot order."""
    states = []

    def walk(public):
        states.append(public)
        if fixed_deal:
            for bid in actions(public, faces, fixed_deal):
                if bid != 'doubt':
                    walk(public + (bid,))
        elif len(public) % 2 == 0:
            for claim in range(last_claim(public) + 1, faces + 1):
                walk(public + (claim,))
        elif public[-1] < faces:
            walk(public + (ACCEPT,))

    walk(())
    return tuple(states)


def last_claim(public):
    claims = public[0::2]
    return claims[-1] if claims else 0


def phase(public):
    return len(public) % 2


def seat(public):
    """Claimant of claim k (1-based) is seat (k-1) % 2; responder after k claims is k % 2."""
    return (len(public) + 1) // 2 % 2


def channel(rolls, faces=FACES):
    index = 0
    for roll in rolls:
        index = faces * index + roll - 1
    return index


def actions(public, faces=FACES, fixed_deal=False):
    """Public action labels in slot order."""
    if fixed_deal:
        bids = tuple(range(public[-1] + 1 if public else 1, 2 * faces + 1))
        return bids + (('doubt',) if public else ())
    if phase(public) == 0:
        return tuple(range(last_claim(public) + 1, faces + 1))
    return ('doubt', 'accept') if public[-1] < faces else ('doubt',)


PUBLIC = public_states()
OBSERVATION = {public: i for i, public in enumerate(PUBLIC)}


def features(public_states=PUBLIC, faces=FACES, fixed_deal=False):
    """Decision phase bit, then one indicator per announced claim value."""
    table = np.zeros((len(public_states), 1 + faces * (2 if fixed_deal else 1)))
    for i, public in enumerate(public_states):
        table[i, 0] = phase(public)
        for claim in public if fixed_deal else public[0::2]:
            table[i, claim] = 1.
    return table


def doubt_payoff(public, rolls):
    """Player-0 utility after a doubt of the latest claim."""
    claimant = (len(public[0::2]) - 1) % 2
    winner = claimant if rolls[-1] >= public[-1] else 1 - claimant
    return 1. if winner == 0 else -1.


def ld6():
    """Materialized history tree: roll (chance), claim, response, terminal."""
    return materialized(LD6Rules())


def ld4():
    """ReBeL one-die, four-face benchmark."""
    return materialized(LiarDiceRules(4, fixed_deal=True))


def materialized(rules):
    def node(state):
        actor = state.actor
        if actor == -1:
            return Node(-1, payoff=state.payoff)
        edges = tuple((probability, node(child)) for probability, child in rules.edges(state))
        if actor == -2:
            return Node(-2, edges)
        own = state.cards[actor]
        return Node(actor, edges, info=(state.public, own), observation=rules.observation(state),
                    channel=channel(own, rules.faces))

    observations = features(rules.public, rules.faces, rules.fixed_deal)
    return compile_tree(node(rules.root), observations, rules.units)


class LiarDiceRules:
    """One-die rules with fixed private deals or repeat claimant rolls."""

    units = 1.
    root = State(-2)

    def __init__(self, faces, *, fixed_deal=False):
        if faces < 2:
            raise ValueError('at least two die faces are required')
        self.faces = faces
        self.fixed_deal = fixed_deal
        self.roll = 1. / faces
        self.public = public_states(faces, fixed_deal)
        self.observations = {public: i for i, public in enumerate(self.public)}

    def observation(self, state):
        return self.observations[state.public]

    def fixed_edges(self, state, public_only):
        if state.actor == -2:
            if public_only:
                yield 1., State(0)
                return
            for left, right in product(range(1, self.faces + 1), repeat=2):
                yield self.roll ** 2, State(0, cards=((left,), (right,)))
            return
        public = state.public
        for action in actions(public, self.faces, self.fixed_deal):
            if action != 'doubt':
                yield 1., State(1 - state.actor, public + (action,), state.cards)
            else:
                payoff = 0.
                if state.cards is not None:
                    quantity, face = divmod(public[-1] - 1, self.faces)
                    matches = sum(die[0] in (face + 1, self.faces) for die in state.cards)
                    winner = 1 - state.actor if matches >= quantity + 1 else state.actor
                    payoff = 1. if winner == 0 else -1.
                yield 1., State(-1, public, state.cards, payoff=payoff)

    def edges(self, state, public_only=False):
        if self.fixed_deal:
            yield from self.fixed_edges(state, public_only)
            return
        public, cards = state.public, state.cards
        if state.actor == -2:
            # The roll belongs to the next claimant, the actor of this public state.
            claimant = seat(public)
            if public_only:
                yield 1., State(claimant, public)
                return
            if cards is None:
                cards = ((), ())
            for die in range(1, self.faces + 1):
                own = list(cards)
                own[claimant] = own[claimant] + (die,)
                yield self.roll, State(claimant, public, tuple(own), (die,))
        elif state.actor >= 0 and phase(public) == 0:
            for claim in actions(public, self.faces):
                yield 1., State(1 - state.actor, public + (claim,), cards, state.data)
        elif state.actor >= 0:
            payoff = 0. if cards is None else doubt_payoff(public, state.data)
            yield 1., State(-1, public, cards, state.data, payoff)
            if public[-1] < self.faces:
                yield 1., State(-2, public + (ACCEPT,), cards, state.data)


class LD6Rules(LiarDiceRules):
    def __init__(self):
        super().__init__(FACES)


class LiarDiceProcedural(ImplicitGame):
    def __init__(self, rules):
        self.path_radix = 2 * rules.faces + 1 if rules.fixed_deal else rules.faces + 2
        self.wide_deal_root = rules.fixed_deal
        super().__init__(rules)

    def info_key(self, state):
        return self.public_paths[state.public], channel(state.cards[state.actor], self.rules.faces)


class LD6Procedural(LiarDiceProcedural):
    def __init__(self, source='ld6'):
        super().__init__(LD6Rules())
