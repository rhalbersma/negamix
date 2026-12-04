# LD4 Negamix calibration

The base is #105 at `7fd50a1aa91b5d8a02d835da8597f777571a2074`. LD4 is a separate calibration track, with no change to the original dashboard. The unit is ReBeL's native single-game payoff. The terminal utilities are ±1 and 1 milli-native is 0.001 native; certification uses the same strict threshold as LD6.

## Rules audit

The upstream revision is `7960a42750f3407ea9eb2c3333d4c2a7961f6df4`. Its YAML config uses one die and four faces. The official solver initializes each player's hand independently, starts player 0, and alternates the actor after a bid. Bids have quantities 1 and 2, ordered by quantity then face. Every raise is strictly increasing. Challenge is available after every bid and forced after the highest bid. The fourth face is wild. A bid is true when the total matching dice across both hands reaches the announced quantity. A true bid awards +1 to the bidder, and a false bid awards +1 to the challenger.

The local adapter uses one-based public bid labels and explicit chance edges for the 16 equiprobable private deals. ReBeL uses zero-based bid IDs and a factored prior. Legal slot order matches ReBeL, with challenge after the raises. The local observation identity retains the full public bid path for perfect recall.

LD6 uses fresh claimant rolls, increasing thresholds on the latest roll, and a separate accept step. Its six-sided rules have no wild face. Both variants use the shared public/action encoding, materialized compiler, procedural traversal, and factorized posterior adapter. The variation in dealing, bid semantics and challenge is explicit in the rules. The regression compares all LD6 materialized arrays bit for bit with the prior source and exercises the established LD6 LP, procedural and NNUE tests.

Upstream sources [configuration](https://github.com/facebookresearch/rebel/blob/7960a42750f3407ea9eb2c3333d4c2a7961f6df4/conf/c02_selfplay/liars_sp.yaml), [rules](https://github.com/facebookresearch/rebel/blob/7960a42750f3407ea9eb2c3333d4c2a7961f6df4/csrc/liars_dice/liars_dice.h), [payoffs](https://github.com/facebookresearch/rebel/blob/7960a42750f3407ea9eb2c3333d4c2a7961f6df4/csrc/liars_dice/subgame_solving.cc).

## Exact reference

There are 8,177 histories (one chance root, 4,096 decisions and 4,080 terminal histories), 256 public decision states, 255 public challenge histories, and 512 information sets and 1,021 sequences including the empty sequence per seat. Independent sequence-form flows have dimensions 513 × 1,021 per seat. The payoff matrix is 1,021 × 1,021 with 4,080 nonzeros. The game value is +0.0625 to player 0. The independent best-response sequence dynamic program checks the LP, uniform and seeded random profiles against full-tree evaluation. Both graph representations agree on information identities, parent sequences, legal actions, seat, multiplicity and two rounds of each optimizer.

The CFR+ realization average reached 9.7811e-7 native in 24,706 rounds. Predictive DCFR+ reached 9.8682e-7 in 265 rounds. Its frozen realization-average policy supplies the Phase A teacher with the same (10^{-6}) reference quality as the LD6 handoff.

## Neural transfer

The width is 256/64 with Gaussian initialization, factorized range inputs, FP64 and persistent Adam. Quantal tremble is 0.0002324, with temperature 0.1 in native payoff units and the autonomous self-Q convention. A and B use the equal-BPV LD6 certification recipe with explicit fitting ranges, as recorded on #105. B restarts the independent exact PDCFR+ teacher from the established neural proposal initialization and retains the Phase A playing network and Adam. Its calibration schedule uses 17 strategic rounds per batch and 128 playing Adam steps per fit. C through E transfer the late LD6 mass-weighted belief and own-realization-weighted policy recipe, using fixed denominators, tiny Played admission at `1/4096`, and the strategic merit safeguard. C fits with explicit ranges, D consumes learned beliefs, and E takes the playing proposal with realization-average targets. All three deployment contexts are evaluated on every fit. A and B work caps reuse the certified LD6 limits of 320 and 96 fits per seed. C–E each require a complete passing 32-fit window.

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python training/ld4_reference.py OUTPUT --rounds 32768
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python training/calibrate_ld4.py OUTPUT --through E
PYTHONPATH=training python -m unittest test_ld4 test_ld6 test_ld6_nnue
```

The phase runner verifies parent artifacts, records its check-after-fit clocks, and stops at the first phase without a paired certificate. The per-fit traces use native exploitability; the stage summaries convert to milli-native. Checkpoints use the existing calibration format and carry the exact training state and Adam optimizers.
