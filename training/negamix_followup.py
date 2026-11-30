"""Measured short training continuations from frozen states. SPDX-License-Identifier: BSL-1.0."""

from time import perf_counter

import numpy as np

from generic_neural_cfr import advance, metric


def continuation(game, state, design, inverse, seed, optimizer, start, neural, guard):
    discounted=optimizer=='dcfr'
    check=tuple(range(1,17,1))+tuple(range(24,129,8))+tuple(range(160,513,32))+(640,1024,2048)
    memory,average=state
    base=(metric(game,memory,design,neural,guard),metric(game,average,design,neural,guard))
    records=[dict(step=start,current_micro=base[0],average_micro=base[1],train_seconds=0.)]
    position,elapsed=start,0.
    for extra in check:
        end=start+extra
        t=perf_counter()
        memory,average=advance(memory,average,game.data,game.groups,design,inverse,neural,
                               position,end,discounted,1.5,.5,2 if discounted else 1,
                               seed,0,0.,guard)[:2]
        elapsed+=perf_counter()-t
        records.append(dict(step=end,current_micro=metric(game,memory,design,neural,guard),
                            average_micro=metric(game,average,design,neural,guard),
                            train_seconds=elapsed))
        position=end
    return records
