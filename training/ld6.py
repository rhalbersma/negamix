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

from generic_neural_tree import Node, compile_tree
from negamix_implicit import ImplicitGame
from negamix_rules import State


FACES = 6
ACCEPT = 0
ROLL = 1. / FACES


def public_states():
    """Every public decision state in depth-first, action-slot order."""
    states = []

    def walk(public):
        states.append(public)
        if len(public) % 2 == 0:
            for claim in range(last_claim(public) + 1, FACES + 1):
                walk(public + (claim,))
        elif public[-1] < FACES:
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


def channel(rolls):
    index = 0
    for roll in rolls:
        index = FACES * index + roll - 1
    return index


def actions(public):
    """Public action labels in slot order."""
    if phase(public) == 0:
        return tuple(range(last_claim(public) + 1, FACES + 1))
    return ('doubt', 'accept') if public[-1] < FACES else ('doubt',)


PUBLIC = public_states()
OBSERVATION = {public: i for i, public in enumerate(PUBLIC)}


def features():
    """Decision phase bit, then one indicator per announced claim value."""
    table = np.zeros((len(PUBLIC), 1 + FACES))
    for i, public in enumerate(PUBLIC):
        table[i, 0] = phase(public)
        for claim in public[0::2]:
            table[i, claim] = 1.
    return table


def doubt_payoff(public, rolls):
    """Player-0 utility after a doubt of the latest claim."""
    claimant = (len(public[0::2]) - 1) % 2
    winner = claimant if rolls[-1] >= public[-1] else 1 - claimant
    return 1. if winner == 0 else -1.


def ld6():
    """Materialized history tree: roll (chance), claim, response, terminal."""

    def roll(public, rolls):
        return Node(-2, tuple((ROLL, decide(public, rolls + (die,)))
                              for die in range(1, FACES + 1)))

    def decide(public, rolls):
        actor = seat(public)
        own = rolls[actor::2]
        if phase(public) == 0:
            edges = tuple((1., decide(public + (claim,), rolls)) for claim in actions(public))
        else:
            edges = [(1., Node(-1, payoff=doubt_payoff(public, rolls)))]
            if public[-1] < FACES:
                edges.append((1., roll(public + (ACCEPT,), rolls)))
            edges = tuple(edges)
        return Node(actor, edges, info=(public, own), observation=OBSERVATION[public],
                    channel=channel(own))

    return compile_tree(roll((), ()), features(), 1.)


class LD6Rules:
    """Reversible rule states for the procedural (Q2) traversal."""

    units = 1.
    root = State(-2)

    def observation(self, state):
        return OBSERVATION[state.public]

    def edges(self, state, public_only=False):
        public, cards = state.public, state.cards
        if state.actor == -2:
            # The roll belongs to the next claimant, the actor of this public state.
            claimant = seat(public)
            if public_only:
                yield 1., State(claimant, public)
                return
            if cards is None:
                cards = ((), ())
            for die in range(1, FACES + 1):
                own = list(cards)
                own[claimant] = own[claimant] + (die,)
                yield ROLL, State(claimant, public, tuple(own), (die,))
        elif state.actor >= 0 and phase(public) == 0:
            for claim in actions(public):
                yield 1., State(1 - state.actor, public + (claim,), cards, state.data)
        elif state.actor >= 0:
            payoff = 0. if cards is None else doubt_payoff(public, state.data)
            yield 1., State(-1, public, cards, state.data, payoff)
            if public[-1] < FACES:
                yield 1., State(-2, public + (ACCEPT,), cards, state.data)


class LD6Procedural(ImplicitGame):
    """Depth-first LD6 histories. A full history has up to 18 edges and at most
    six alternatives per node, so radix 8 keeps path identities below 2**54."""

    path_radix = 8

    def __init__(self, source='ld6'):
        super().__init__(LD6Rules())

    def info_key(self, state):
        return self.public_paths[state.public], channel(state.cards[state.actor])
