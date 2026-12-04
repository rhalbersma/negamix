# SPDX-License-Identifier: BSL-1.0
"""Read-only bridge to Codex's pinned LD4 reference (#128, research/ld4-calibration @ 970bc35).

`enumerate_reference` is executed verbatim from training/ld4_reference.py at that commit (extracted by AST so that
the module's unrelated training imports are not loaded); Seat, Game, payoff, flows come from training/ld6_reference.py
at the same commit. Nothing is modified. CODEX_TRAINING must point to `git archive 970bc35 training` (read-only)."""
import ast, os, sys
from itertools import product
import numpy as np
from scipy.optimize import linprog

PIN = '970bc35'
ROOT = os.environ.get('CODEX_TRAINING', '/home/claude/codex_ld4/training')

def load():
    sys.path.insert(0, ROOT)
    import ld6_reference as ref
    src = open(os.path.join(ROOT, 'ld4_reference.py')).read()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == 'enumerate_reference')
    ns = dict(Seat=ref.Seat, Game=ref.Game, product=product)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'ld4_reference.py@' + PIN, 'exec'), ns)
    game = ns['enumerate_reference']()
    return ref, game, ref.payoff(game), [ref.flows(s) for s in game.seats]

class Bridge:
    """Sequence maps engine <-> Codex for LD4 and an independent LP NashConv on Codex's sequence form."""
    def __init__(self, G):
        self.ref, self.game, self.A, self.fl = load(); self.G = G
        self.maps = []
        for p in (0, 1):
            seat = self.game.seats[p]; m = np.zeros(G.n[p], dtype=int)       # engine seq -> Codex seq
            for key, i in G.ikey[p].items():
                _, die, bids = key; j = seat.keys[(tuple(bids), die)]
                assert len(seat.labels[j]) == len(G.iset[p][i]['seqs'])
                for off, s in enumerate(G.iset[p][i]['seqs']): m[s] = seat.first[j] + off
            assert len(set(m[1:])) == G.n[p] - 1 and seat.sequences == G.n[p]
            self.maps.append(m)
    def to_codex(self, p, r):
        out = np.zeros(self.game.seats[p].sequences); out[self.maps[p]] = r; return out
    def check_isomorphic(self):
        """Engine payoff matrix equals Codex's under the sequence maps (exactly)."""
        A = self.G.A.tocoo(); B = self.A.tocsr()
        err = max(abs(B[self.maps[0][i], self.maps[1][j]] - v) for i, j, v in zip(A.row, A.col, A.data))
        return float(err), int(A.nnz), int(self.A.nnz)
    def br(self, p, r_other_codex):
        """Best-response value of seat p against the other's (Codex-indexed) realization, by LP on Codex flows."""
        E, e = self.fl[p]
        c = -(self.A @ r_other_codex) if p == 0 else (self.A.T @ r_other_codex)
        tol = self.ref.TOLERANCE                                  # Codex's pinned LP tolerance
        res = linprog(c, A_eq=E, b_eq=e, bounds=[(0, None)] * E.shape[1], method='highs',
                      options=dict(primal_feasibility_tolerance=tol, dual_feasibility_tolerance=tol)); assert res.status == 0
        return -res.fun
    def nashconv(self, x, y):
        xc, yc = self.to_codex(0, x), self.to_codex(1, y)
        return self.br(0, yc) + self.br(1, xc)
