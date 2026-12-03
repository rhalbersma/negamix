# SPDX-License-Identifier: BSL-1.0
"""Activation gates of the matched-cost harness (design section 8). Each gate returns {status, evidence}; status is
'pass', 'fail' or 'not-applicable'. `require` raises `native_s0_driver.Refusal` (exit code 3, mapped to Blocked)
with a machine-readable reason when any required gate did not pass. Nothing here certifies anything: certification
evidence is read from the calibration controller's own archived matrix (#105, read-only).

Gates evaluated here:
  G-PIN      core engine paths byte-identical to 78c19ed with build evidence (S0 driver `engine_pin`); the extension
             pinned by tree hash (and its build evidence); engine 0.1.1 refused
  G-S0       the controller reports S0 Certified for the game, on the pinned engine revision
  G-NET      each network is either certified (E Certified on both seeds, same widths, artifact SHA-256 equal to the
             certificate's) or declared exploratory (never described as certified)
  G-LADDER   (H1) the networks are one #104 recipe and phase that differ only in widths, and export to the engine's
             chart exactly
  G-INF      native inference parity <= 1e-12 against the verified NumPy path and the controller's PyTorch outputs
  G-SCORE    the engine's exact scorer equals the checkpoint chart's on its test profiles to 1e-12
  G-WORK     the counter-mapping audit (design P1, matched_cost_work_audit) has passing evidence for KP3, LP3 round
             and S(4), made for the current H1 work mapping (source fingerprint)
  G-NATIVE   the native neural provider is present (extension 0.2.0); per record also dispatch < 1% of wall
  G-TIME     host conditions of a timed sample (single pinned CPU, one thread, load below the threshold)
"""

import json
import os
from pathlib import Path

import native_s0_driver as driver
from native_s0_driver import ENGINE_REF, Refusal

ROOT = Path(__file__).resolve().parent.parent
MATRIX = 'results/calibration/report/matrix.json'
WORK_AUDIT = ROOT/'results'/'matched-cost'/'evidence'/'work-audit.json'
PARITY_LIMIT = 1e-12
LOAD_LIMIT = 1.5
EXTENSION_VERSION = '0.2.0'
REQUIRED = {
    'H1': ('G-PIN', 'G-S0', 'G-NET', 'G-LADDER', 'G-INF', 'G-SCORE', 'G-WORK', 'G-NATIVE', 'G-TIME'),
}
EARLY = ('G-S0', 'G-NET')          # evaluated from the controller's matrix before anything is loaded


def gate(status, **evidence):
    return dict(status=status, evidence=evidence)


def load_matrix(controller, path=MATRIX):
    p = Path(controller)/path
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def g_s0(matrix, game):
    if matrix is None:
        return gate('fail', reason='no controller matrix: S0 certification evidence is missing')
    entry = matrix.get('games', {}).get(game, {}).get('S0')
    if entry is None:
        return gate('fail', reason=f'no S0 entry for {game}')
    if entry.get('status') != 'Certified':
        return gate('fail', reason=f"S0 {entry.get('status')}: {entry.get('reason', '')}", s0=entry)
    # the controller records the pinned revision as `engine_revision` (#105 at 4ffdf2b); `s8_revision` is the
    # driver-contract name. Either must equal the full pin; a missing revision fails.
    revision = entry.get('engine_revision', entry.get('s8_revision'))
    if revision != ENGINE_REF:
        return gate('fail', reason=f"S0 certified on {revision}, not {ENGINE_REF}")
    if entry.get('scope', 'root-mode') != 'root-mode':
        return gate('fail', reason=f"S0 certified for scope {entry.get('scope')}; H1 deploys in root mode")
    return gate('pass', s0=entry)


def g_net(matrix, game, networks):
    """networks: [{id, status: certified|exploratory, width: [acc, hidden], seeds: {seed: {sha256}}}]."""
    out = {}
    for n in networks:
        if n.get('status') == 'exploratory':
            out[n['id']] = dict(status='exploratory', note='pinned and parity-checked; not controller-certified')
            continue
        if n.get('status') != 'certified':
            return gate('fail', reason=f"network {n['id']}: status must be certified or exploratory")
        e = (matrix or {}).get('games', {}).get(game, {}).get('E')
        if not e or e.get('status') != 'Certified':
            return gate('fail', reason=f"network {n['id']}: no certified E stage for {game}")
        width = e.get('identity', {}).get('config', {}).get('width')
        if list(width or []) != list(n['width']):
            return gate('fail', reason=f"network {n['id']}: certified width {width}, declared {n['width']}")
        for seed, art in n['seeds'].items():
            cert = e.get('seeds', {}).get(str(seed), {}).get('artifact', {})
            if cert.get('sha256') != art.get('sha256'):
                return gate('fail', reason=f"network {n['id']} seed {seed}: artifact differs from the certificate")
        out[n['id']] = dict(status='certified', stage='E', width=width)
    return gate('pass', networks=out)


def g_pin(plan, root=ROOT):
    version = root/'cpp'/'include'/'negamix'/'version.hpp'
    if version.exists() and '0.1.1' in version.read_text():
        return gate('fail', reason='engine 0.1.1 is not migrated; the harness runs the pinned 0.1.0 (78c19ed)')
    if plan.get('s8_revision') != ENGINE_REF:
        return gate('fail', reason=f"plan pins {plan.get('s8_revision')}, the harness runs {ENGINE_REF}")
    try:
        _, core = driver.engine_pin(root)
        module, ext = driver.extension_pin(plan['extension_revision'], root)
    except Refusal as exc:
        return gate('fail', reason=str(exc))
    except KeyError:
        return gate('fail', reason='plan has no extension_revision')
    if ext['extension_tree'] != plan.get('extension_tree'):
        return gate('fail', reason=f"extension tree {ext['extension_tree']} differs from the plan's")
    if getattr(module, 'extension_version', None) != EXTENSION_VERSION:
        return gate('fail', reason='the built extension is not 0.2.0 (native neural provider)')
    return gate('pass', core=core, extension=ext)


def g_ladder(prepared):
    """prepared: [{id, meta (export meta), chart_identity: bool}] for the networks of one game."""
    if not prepared:
        return gate('fail', reason='no networks')
    keys = set()
    widths = []
    for p in prepared:
        meta = p['meta']
        if not p.get('chart_identity'):
            return gate('fail', reason=f"{p['id']}: chart identity with the engine not established")
        keys.add((meta['cfg'].get('game'), meta['setup'].get('phase'), meta['setup'].get('recipe'),
                  meta['joint_input'], meta['independent_chance']))
        widths.append((meta['accumulator'], meta['width']))
    if len(keys) != 1:
        return gate('fail', reason=f'networks differ in game, phase, recipe or input layout: {sorted(keys)}')
    return gate('pass', recipe=sorted(keys)[0], widths=sorted(set(widths)))


def g_inf(prepared, limit=PARITY_LIMIT):
    worst = {}
    for p in prepared:
        par = p.get('parity')
        if not par:
            return gate('fail', reason=f"{p['id']}: no parity evidence")
        for k, v in par.items():
            worst[k] = max(worst.get(k, 0.), float(v))
    bad = {k: v for k, v in worst.items() if not v <= limit}
    return gate('fail' if bad else 'pass', worst=worst, limit=limit, **({'over': bad} if bad else {}))


def g_score(prepared, limit=PARITY_LIMIT):
    worst = max((p.get('exploit_units_max_abs', float('inf')) for p in prepared), default=float('inf'))
    return gate('pass' if worst <= limit else 'fail', exploit_units_max_abs=worst, limit=limit)


def g_work(path=WORK_AUDIT):
    """Passes only on passing audit evidence (`matched_cost_work_audit`) that covers every required case and was
    produced for the H1 mapping as it is now (the mapping's source fingerprint)."""
    if not Path(path).is_file():
        return gate('fail', reason='the counter-mapping audit (design P1) has no evidence yet')
    data = json.loads(Path(path).read_text())
    if data.get('status') != 'pass':
        return gate('fail', reason='the counter-mapping audit failed', audit=str(path))
    import matched_cost_work_audit as audit
    cases = data.get('cases', {})
    missing = [c for c in audit.REQUIRED_CASES if cases.get(c, {}).get('status') != 'pass']
    if missing:
        return gate('fail', reason=f'the counter-mapping audit has no passing case {missing}', audit=str(path))
    current = audit.mapping_fingerprint()
    if data.get('provenance', {}).get('mapping_fingerprint') != current:
        return gate('fail', reason='the audited work mapping differs from the current H1 mapping: rerun '
                                   'matched_cost_work_audit.py', audit=str(path))
    return gate('pass', audit=str(path), mapping_fingerprint=current, commit=data['provenance'].get('commit'))


def g_native(module):
    ok = hasattr(module, 'NativeNetwork') and getattr(module, 'extension_version', None) == EXTENSION_VERSION
    return gate('pass' if ok else 'fail', extension_version=getattr(module, 'extension_version', None))


def g_time(limit=LOAD_LIMIT):
    affinity = sorted(os.sched_getaffinity(0))
    threads = {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')}
    load = os.getloadavg()
    ok = len(affinity) == 1 and all(v == '1' for v in threads.values()) and load[0] <= limit
    return gate('pass' if ok else 'fail', affinity=affinity, threads=threads, load=list(load), limit=limit)


def require(gates, hypothesis, only=None):
    names = [g for g in REQUIRED[hypothesis] if only is None or g in only]
    failed = {g: gates.get(g, gate('fail', reason='not evaluated'))['evidence'].get('reason', 'failed')
              for g in names if gates.get(g, {}).get('status') not in ('pass', 'not-applicable')}
    if failed:
        raise Refusal(json.dumps(dict(hypothesis=hypothesis, failed=failed), sort_keys=True))
