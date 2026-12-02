"""Swap one frozen SoG boundary head at a time. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
import json
from pathlib import Path

from benchmark_sog_native import deployment, instrument
from sog_native_frontier import NativeFrontierSoG
from sog_nnue_boundary import load_nnue
from test_sog_nnue_boundary import CHECKPOINT
from test_sog_procedural import agents


class Hybrid:
    def __init__(self, native, reference, nnue_values):
        self.native = native
        self.reference = reference
        self.nnue_values = nnue_values

    def infer_batch(self, obs, factors):
        nnue_value, nnue_prior = self.native.infer_batch(obs, factors)
        cvpn_value, cvpn_prior = self.reference._predict(obs, factors)
        return (nnue_value, cvpn_prior) if self.nnue_values else (cvpn_value, nnue_prior)


class ProfileHandoff(NativeFrontierSoG):
    def _handoff_terms(self, result, children, hero):
        return [ctx.chance*result.reached[ctx.path][1][hero]*result.values[ctx.path][1-hero]
                for ctx in children]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--profile-control', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    opt = parser.parse_args()
    materialized, python, mapping, _ = agents()
    native, _ = load_nnue(CHECKPOINT, python.chart)
    with opt.output.open('x') as out:
        if opt.profile_control:
            for label, predictor in (('cvpn', None), ('nnue', native)):
                agent = ProfileHandoff(python.chart, python.model, predictor=predictor)
                clock = instrument(agent)
                for simulations in (17, 64):
                    row = deployment(agent, materialized.chart, mapping, simulations, (0, 42), clock)
                    print(json.dumps(dict(model=label, handoff='profile', **row)), file=out, flush=True)
            return
        for values in (False, True):
            predictor = Hybrid(native, python, values)
            agent = NativeFrontierSoG(python.chart, None, predictor=predictor)
            clock = instrument(agent)
            for simulations in (17, 64):
                row = deployment(agent, materialized.chart, mapping, simulations, (0, 42), clock)
                print(json.dumps(dict(nnue_head='values' if values else 'prior', **row)), file=out, flush=True)


if __name__ == '__main__':
    main()
