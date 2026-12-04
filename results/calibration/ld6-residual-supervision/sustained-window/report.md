# LD6 checkpointed Phase C window tranche

The Leduc priority run released two CPU slots. We resumed the separate
LD6 Phase C study from the immutable certified Phase B pair, using the
exact tiny Played admission and own-realization/mass weighting established
in the earlier diagnostic. Fits 1–4 reproduced the archived incumbent
fingerprints exactly. Fits 5–8 are new. Every candidate improved the
weighted policy objective and met the unchanged deployment budget under
all three exact contexts. Each seed took 136 strategic rounds and 1,024
playing Adam steps, plus 1,024 proposal Adam steps.

The worst-context window maxima were 0.261 and 0.534 milli-native on seeds
0 and 42, and the fit-8 endpoints were 0.123 and 0.187. The eight-fit
tranche is provisional. The full 32-fit paired certification remains
open, and the original Phase C failure is retained.

This directory retains the standard gzip loop checkpoint and versioned
experiment metadata at fits 4 and 8. The checkpoint contains the frozen
starting certificate identity, both Adam optimizers, all exact teacher
state and clocks, the fixed denominators, and RNG. To resume, run the
same audit with the certified B matrix and guard, select the saved fit-8
checkpoint with `--resume-checkpoint` and the trace's `--resume-sha256`,
and set the intended absolute fit count. The current playing weights,
proposal weights and their optimizer state resume together.
