"""Finite-block economic requests and the exact scalar specialization. BSL-1.0."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Request:
    threshold: float
    price: float
    tolerance: float = 0.

    def child(self, weight, other=0.):
        if not 0. <= weight <= 1.:
            raise ValueError('invalid fixed linear downstream weight')
        return Request((self.threshold-other)/weight if weight else np.inf,
                       self.price/weight if weight else np.inf,
                       self.tolerance/weight if weight else np.inf)

    def surplus(self, gain, seconds):
        return gain-self.price*seconds


def economic_choice(offers, request, deadline=np.inf):
    """Choose positive expected surplus. This does not certify value."""
    eligible=[k for k,g,c in offers if c<=deadline and request.surplus(g,c)>0.]
    values={k:request.surplus(g,c) for k,g,c in offers}
    return max(eligible,key=values.get) if eligible else None


def negamax(tree, alpha=-np.inf, beta=np.inf, reverse=False):
    """Exact fail-soft negamax; return score and visited-node work."""
    if not isinstance(tree,tuple):
        return float(tree),1
    best, visited=-np.inf,1
    for child in (reversed(tree) if reverse else tree):
        value,count=negamax(child,-beta,-alpha,reverse)
        visited+=count
        best=max(best,-value)
        alpha=max(alpha,best)
        if alpha>=beta:
            break
    return best,visited


def aspiration(tree, guess, width, reverse=False):
    value,nodes=negamax(tree,guess-width,guess+width,reverse)
    if value<=guess-width or value>=guess+width:
        value,extra=negamax(tree,reverse=reverse)
        return value,nodes+extra,True
    return value,nodes,False


def ridge(x, y, penalty=.02):
    center=x.mean(0)
    scale=np.maximum(1e-8,x.std(0))
    x=(x-center)/scale
    design=np.column_stack((np.ones(len(x)),x))
    weights=np.linalg.solve(design.T@design+penalty*np.eye(design.shape[1]),design.T@y)

    def predict(x):
        return np.column_stack((np.ones(len(x)),(x-center)/scale))@weights

    return predict
