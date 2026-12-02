# SPDX-License-Identifier: BSL-1.0
import json
from time import perf_counter

from sog_native_controller import CompiledSoG
from sog_native_frontier import NativeFrontierSoG
from test_sog_procedural import agents

a, ref, mapping, _ = agents()
engines = (NativeFrontierSoG(ref.chart, ref.model), CompiledSoG(ref.chart, ref.model))
for engine in engines:
    engine.evaluate(1, 0)
for budget in (17, 64):
    for seed in (0, 42):
        for agent in engines[::(-1 if seed else 1)]:
            start = perf_counter()
            p, work = agent.evaluate(budget, seed)
            sec = perf_counter()-start
            print(json.dumps(dict(backend=type(agent).__name__, simulations=budget, seed=seed, seconds=sec,
                                  mbb=a.chart.score(p[mapping])/2, work=vars(work))), flush=True)
