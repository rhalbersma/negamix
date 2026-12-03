# SPDX-License-Identifier: BSL-1.0
"""Read-only differential audit of the controller's native exact Phase B teacher (`calibration_native_teacher.py`,
research/calibration-controller a268202, unchanged at 69cadce) against this engine's exact semantics.

Two processes, never sharing imports:
  theirs  `python -I audit_native_teacher.py --side theirs CONTROLLER OUT.npz`: only the controller checkout's
          training/ (and its own built negamix_cpp) on the path. For kuhn, lp3 and ld6 it records:
            * the initial strategic state, and the state after teacher.advance 0 -> 7 (PDCFR+), and after 0 -> 3,
              JSON snapshot round trip, restore, 3 -> 7;
            * the information-set structure the adapter checks (groups, counts, seats, native against Python) and
              the native parent sequences it does not check (compared here with this engine's);
            * the Python backend's PDCFR+ advance 0 -> 7 (the reference the adapter replaces);
            * the Python backend's exploitability of a Dirichlet(1) profile (seed 11);
  ours    this repository's negamix_cpp (78c19ed) advances the same initial state 0 -> 7 with PDCFR+ and the native
          search module evaluates the same profile; everything is compared bitwise / to 1e-12.

    python training/audit_native_teacher.py --controller <checkout> [--output results/native-s0/teacher-audit.json]
"""

from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import sys
import tempfile

GAMES = (('kuhn', 'kuhn'), ('lp3', 'leduc'), ('ld6', 'ld6'))
ROUNDS, SPLIT = 7, 3


def theirs(controller, output):
    sys.path.insert(0, str(Path(controller)/'training'))
    import numpy as np
    from calibration_native_teacher import NativePhaseBTeacher
    from closed_loop_graph import MaterializedBackend
    from four_quadrant_cfr import initial

    out = {}
    for name, _ in GAMES:
        base = MaterializedBackend(name)
        width = base.game.tree[-1]
        start = initial(base.counts, width)
        out[f'{name}/initial'] = np.stack(start)
        full = NativePhaseBTeacher(base, name, 'pdcfr+')
        state = tuple(a.copy() for a in start)
        full.advance(state, 0, ROUNDS)
        out[f'{name}/advanced'] = np.stack(state)
        split = NativePhaseBTeacher(base, name, 'pdcfr+')
        part = tuple(a.copy() for a in start)
        split.advance(part, 0, SPLIT)
        resumed = NativePhaseBTeacher(base, name, 'pdcfr+')
        resumed.restore(json.loads(json.dumps(split.snapshot())), SPLIT)
        resumed.advance(part, SPLIT, ROUNDS)
        out[f'{name}/resumed'] = np.stack(part)
        info = full.native.info()
        py = base.game.game
        for key in ('groups', 'counts', 'seats', 'parents'):
            out[f'{name}/native_{key}'] = np.asarray(info[key])
        for key in ('groups', 'counts', 'seats'):                  # the Python Tree has no parent sequences
            out[f'{name}/python_{key}'] = np.asarray(getattr(py, key))
        control = tuple(a.copy() for a in start)                   # the Python PDCFR+ reference
        base.advance(control, 0, ROUNDS)
        out[f'{name}/python_advanced'] = np.stack(control)
        g = np.random.default_rng(11)
        p = np.zeros((len(base.counts), width))
        for i, c in enumerate(base.counts):
            p[i, :c] = g.dirichlet(np.ones(c))
        out[f'{name}/profile'] = p
        out[f'{name}/exploit'] = np.float64(base.exploit(p))
        try:
            full.advance(tuple(a.copy() for a in start), 1, 2)
            out[f'{name}/clock_guard'] = np.int8(0)
        except ValueError:
            out[f'{name}/clock_guard'] = np.int8(1)
    np.savez_compressed(output, **out)


def ours(data):
    import numpy as np
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from cpp_backend import load as load_cpp
    from native_search import load as load_search
    cpp, ns = load_cpp(), load_search()
    report = {}
    for name, native in GAMES:
        start = [np.ascontiguousarray(a) for a in data[f'{name}/initial']]
        game = cpp.Game(native, 'materialized')
        game.advance(*start, 0, ROUNDS, 'pdcfr+')
        theirs_state = data[f'{name}/advanced']
        row = dict(
            pdcfr_bitwise=all(np.array_equal(a.view(np.uint64), b.view(np.uint64)) for a, b in zip(start, theirs_state)),
            resume_bitwise=bool(np.array_equal(data[f'{name}/resumed'].view(np.uint64), theirs_state.view(np.uint64))),
            checked_structure={k: bool(np.array_equal(data[f'{name}/native_{k}'], data[f'{name}/python_{k}']))
                               for k in ('groups', 'counts', 'seats')},
            python_bitwise=bool(np.array_equal(data[f'{name}/python_advanced'].view(np.uint64), theirs_state.view(np.uint64))),
            engine_structure_equal={k: bool(np.array_equal(np.asarray(ns.game_info(native)[k]), data[f'{name}/native_{k}']))
                                    for k in ('groups', 'counts', 'seats', 'parents')},
            exploit_abs_diff=float(abs(ns.exploit(native, data[f'{name}/profile']) - float(data[f'{name}/exploit']))),
            clock_guard=bool(data[f'{name}/clock_guard']))
        report[name] = row
    return report


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--side':
        theirs(sys.argv[3], sys.argv[4])
        return
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--controller', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    import numpy as np
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)/'theirs.npz'
        subprocess.run([sys.executable, '-I', str(Path(__file__).resolve()), '--side', 'theirs', str(args.controller),
                        str(out)], check=True)
        with np.load(out) as data:
            report = ours({k: data[k] for k in data.files})
    revision = subprocess.run(['git', '-C', str(args.controller), 'rev-parse', 'HEAD'], capture_output=True,
                              text=True).stdout.strip()
    result = dict(controller_revision=revision, engine='78c19ed08e9e5faee0ca6f3327a6c627feba3941', rounds=ROUNDS,
                  split=SPLIT, games=report)
    print(json.dumps(result, indent=1))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=1, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
