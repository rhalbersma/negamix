# SPDX-License-Identifier: BSL-1.0
"""LD4 (ReBeL one-die four-face Liar's Dice) as a game for the C5 sequence-form engine.

Rules as audited on #128 (`docs/ld4-calibration.md`, `training/ld4_reference.py`): 16 equiprobable private deals,
player 0 starts, bids 0..7 ordered by quantity (1, 2) then face (0..3), strictly increasing, challenge (8) available
after every bid and forced after bid 7, face 3 wild, a true bid pays +1 to the bidder, a false bid +1 to the
challenger. This adapter is checked against #128's reference counts and game value; it is not a second environment.
"""

class LD4:
    def root(self): return ('deal',)
    def terminal(self, s): return s[0] == 'play' and s[4]
    def chance(self, s):
        if s[0] == 'deal': return [(1. / 16., ('play', a, b, (), False)) for a in range(4) for b in range(4)]
        return None
    def player(self, s): return len(s[3]) % 2
    def infoset(self, s): p = self.player(s); return (p, s[1 + p], s[3])
    def actions(self, s):
        bids = s[3]; last = bids[-1] if bids else -1
        out = [(str(b), s[:3] + (bids + (b,), False)) for b in range(last + 1, 8)]
        if bids: out.append(('C', s[:3] + (bids, True)))
        return out
    def utility(self, s):
        _, d0, d1, bids, _ = s; actor = len(bids) % 2; last = bids[-1]
        quantity, face = 1 + last // 4, last % 4
        valid = sum(d == face or d == 3 for d in (d0, d1)) >= quantity
        return float(2 * actor - 1) if valid else float(1 - 2 * actor)
    def pub(self, s):
        if s[0] != 'play': return ''
        return ','.join(map(str, s[3])) + ('|C' if s[4] else '')
