# SPDX-License-Identifier: BSL-1.0
"""The native neural provider (extension 0.2.0): construction from a checkpoint's chart and weights.

`negamix_search_ext.NativeNetwork(weights, chart)` holds the native NNUE (cpp-ext inference/nnue.hpp) and the training
chart; `Search.set_native_neural(net)` installs it as the search's neural provider, so S6 continuation
reconstruction and every network forward run in C++ with no Python call per seat update (the matched-cost design,
P3). Semantics are those of `neural_boundary.FrozenNetwork.reconstruct` through `Provider`, tested to 1e-12 against
the PyTorch path and the NumPy incremental path (`test_native_provider.py`).

Two sources:
* `from_frozen(network)`: a `neural_boundary.FrozenNetwork` (this repository's checkpoints, PyTorch path);
* `from_export(export)`: an S0 export (`s0_export.py`, written by the controller's own code), the route by which
  #104 checkpoints enter the engine. Games whose private channels refine along a path (LD6) need the chart's
  type-prefix map, which the export does not carry: they are refused here.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT/'cpp-ext'/'build'
WEIGHTS = ('transform.weight', 'transform_bias', 'shared.weight', 'shared.bias', 'strategic.weight', 'strategic.bias',
           'value.weight', 'value.bias', 'policy.weight', 'policy.bias')
REFINING = {'ld6'}                    # private channels refine along a public path: a type-prefix map is required


def load_module():
    if str(BUILD) not in sys.path:
        sys.path.insert(0, str(BUILD))
    import negamix_search_ext
    return negamix_search_ext


def _chart(T, A, joint, independent, scale, indices, offsets, parent, depth, seat, type_mask, legal, chance,
           factors, prefix, row_obs, row_rank, counts):
    c = dict(types=int(T), actions=int(A), joint_input=bool(joint), independent=bool(independent), scale=float(scale),
             feature_indices=np.ascontiguousarray(indices, np.int64),
             feature_offsets=np.ascontiguousarray(offsets, np.int64),
             parent=np.ascontiguousarray(parent, np.int64), depth=np.ascontiguousarray(depth, np.int64),
             seat=np.ascontiguousarray(seat, np.int64), type_mask=np.ascontiguousarray(type_mask, np.uint8),
             legal=np.ascontiguousarray(legal, np.uint8), row_obs=np.ascontiguousarray(row_obs, np.int64),
             row_rank=np.ascontiguousarray(row_rank, np.int64), counts=np.ascontiguousarray(counts, np.int64),
             prefix=None if prefix is None else np.ascontiguousarray(prefix, np.int64))
    if independent:
        c['factor0'] = np.ascontiguousarray(factors[0], np.float64)
        c['factor1'] = np.ascontiguousarray(factors[1], np.float64)
    else:
        c['chance'] = np.ascontiguousarray(chance, np.float64)
    return c


def from_frozen(network, module=None):
    """NativeNetwork from a FrozenNetwork (weights from its PyTorch state dict, chart from its training game)."""
    module = module or load_module()
    sd = {k: v.detach().double().numpy() for k, v in network.net.state_dict().items()}
    g = network.game
    T, A = network.T, network.A
    width = sd['shared.weight'].shape[0]
    joint = sd['strategic.weight'].shape[1] == width + 2*T + T*T
    independent = network.factors is not None
    chart = _chart(T, A, joint, independent, network.scale, g.features.indices.numpy(), g.features.offsets.numpy(),
                   g.parent, g.depth, g.seat, network.type_mask, g.legal, g.chance, network.factors, network.prefix,
                   g.row_obs, g.row_rank, np.asarray(network.counts))
    return module.NativeNetwork({k: np.ascontiguousarray(sd[k]) for k in WEIGHTS}, chart)


def from_export(export, module=None):
    """NativeNetwork from an S0 export (npz mapping), refusing games that need a type-prefix map."""
    module = module or load_module()
    meta = json.loads(str(export['meta']))
    if meta['cfg']['game'] in REFINING:
        raise ValueError(f"{meta['cfg']['game']}: the export carries no type-prefix map; use from_frozen")
    factors = (export['chance_factors_0'], export['chance_factors_1']) if meta['independent_chance'] else None
    chart = _chart(meta['types'], meta['actions'], meta['joint_input'], meta['independent_chance'], meta['scale'],
                   export['feature_indices'], export['feature_offsets'], export['parent'], export['depth'],
                   export['seat'], export['type_mask'], export['legal'], export['chance'], factors, None,
                   export['row_obs'], export['row_rank'], export['counts'])
    return module.NativeNetwork({k: np.ascontiguousarray(export[f'w:{k}'], np.float64) for k in WEIGHTS}, chart)


def layouts(search):
    """Boundary layout of a search, as the native override reads it: observation, channels, continuation rows."""
    rows = search.continuation_rows()
    return [dict(observation=int(b['observation']), channels0=np.asarray(b['channels0'], np.int64),
                 channels1=np.asarray(b['channels1'], np.int64), rows=np.asarray(rows[k], np.int64))
            for k, b in enumerate(search.info()['boundary'])]
