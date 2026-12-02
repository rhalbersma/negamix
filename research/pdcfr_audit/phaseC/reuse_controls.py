# SPDX-License-Identifier: BSL-1.0
"""Time matched unguarded reach reuse and guarded full-depth optimization."""
import json
from time import perf_counter

import negamix_cpp
import numpy as np

from native_bh_benchmark import initial


def main():
    result = []
    for name, rounds in (('leduc', 30000), ('ld6', 3000)):
        outputs = {}
        for variant in ('pdcfr+', 'h-pdcfr+'):
            for mode in ('ordinary', 'reuse', 'guarded'):
                game = negamix_cpp.Game(name, 'materialized')
                info = game.info()
                state = initial(game, info)
                budget = negamix_cpp.PredictionBudget()
                start = perf_counter()
                if mode == 'ordinary':
                    game.advance(*state, 0, rounds, variant)
                elif mode == 'reuse':
                    game.advance_reuse(*state, 0, rounds, variant)
                else:
                    guard = 'b-pdcfr+' if variant == 'pdcfr+' else 'bh-pdcfr+'
                    scratch = game.advance_guarded(*state, rounds, budget, guard)
                elapsed = perf_counter()-start
                if mode == 'ordinary':
                    outputs[variant] = state
                else:
                    for a, b in zip(outputs[variant], state, strict=True):
                        np.testing.assert_array_equal(a.view(np.uint64), b.view(np.uint64))
                result.append(dict(game=name, variant=variant, mode=mode, rounds=rounds,
                                   seconds=elapsed, history_visits=int(info['histories']*rounds*(4 if mode == 'ordinary' else 3)),
                                   scratch_bytes=scratch if mode == 'guarded' else 0,
                                   budget_bytes=budget.memory_bytes if mode == 'guarded' else 0,
                                   budget_checkpoint=budget.checkpoint() if mode == 'guarded' else None))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
