# Resume G0–S0 calibration

Base checkpoint evidence is published at `3698082`. No certification threshold, architecture, objective, optimizer, or clock was changed for the resumed lanes.

- **LP3, Phase B.** The replay holds each seed's exact failed-B strategy and target construction fixed and continues the playing network and Adam moments. See `training/calibration_retreat.py`. If both frozen fits eventually sustain the gate, compare 128 and 256 playing Adam steps per 17 strategic rounds from the same saved moving-teacher state. Until then, a fixed-budget improvement does not diagnose capacity or isolate tracking.
- **LP13, Phase A.** The 128/64 exact-range SoG PV continuation resumes the 128-total-fit models to the next absolute controller limit of 128 additional fits from the original warm-start boundary, which is 192 total fits. The matching original teacher and both Adam states stay fixed.
- **LD6, Phase A.** The 256/64 equal BPV continuation targets 96 total fits, including the 32-fit warm start. The earlier sustained LD6 result in `docs/ld6-four-quadrant.md` used `closed_loop_cfr.py`, two public-only policy nets for current and deployed strategies, 128 Adam steps per net, and exact moving PDCFR+ feedback. It did not train a belief objective or consume learned ranges. It sustained one milli at 113 and 127 fits using a 32-fit window on the deployed average policy. This Phase A experiment uses a single BPV playing network, factorized range inputs, quantal perturbation and a frozen teacher. Its gate evaluates three deployment contexts. The earlier policy-only certificate cannot validate the BPV dependency.
- **Mia, Phase A.** Using the exact independently evaluated autonomous BH teacher, W64 shared structured features and exact-range PV, both seeds resumed at Adam step 2,560 and reached step 4,096. Own-strategy whole-game exploitability was 11.562 and 10.065 mBB/hand. Mean scalar continuation error was 3.784 and 3.952 mBB, with maxima 14.493 and 24.524 mBB. The gate remains failed. The next fixed-capacity endpoint is step 8,192 if improvement continues.
- **Native teacher.** The isolated exact-feedback Phase B adapter passed bitwise split/resume and native recurrence checks on MP, KP3, LP3 and LD6. Native PDCFR+ also matched the existing Python teacher's state bitwise. In a four-fit LP3 pilot, every run used 68 exact strategic rounds and 512 additional playing Adam steps. B accepted full prediction in all 68 rounds and matched PDCFR+ on both seeds. BH accepted half prediction in all 68 rounds. This is an integration pilot. Guarded C–E and sustained matched runs have separate gates. There are no learned improvement accounts in the update path.

The native S8 benchmark dependency remains separate. It does not participate in or block any run listed above.

The first detached workers exited during host execution. Resumption uses the last atomic state; traces written after that state are deterministically replayed. The Mia 4,096 checkpoints and the native test and pilot completed before resumption.

## Reproduce the new controls

Run from the repository root with the archived evidence unpacked into `work/calibration` and the existing dependencies installed. Build the #91 native optimizer before the native test or pilot. Use its build path in `NEGAMIX_CPP_BUILD`.

```sh
python training/calibration_retreat.py work/calibration . work/lp3-frozen \
  --game lp3 --stage B --fits 64
PYTHONPATH=training python -m unittest -v test_calibration_native_teacher
python training/calibration_native_probe.py work/calibration work/native-pilot --game lp3 --fits 4
python training/mia_value_phase_a.py --profile results/mia-autonomous/bottom-up-bh.npz \
  --objective pv --policy-coefficient .05 --policy-reduction mean --steps 4096 \
  --resume-checkpoints results/calibration/report/mia/autonomous-pv-p0.05-mean-64-0-2560.pt \
    results/calibration/report/mia/autonomous-pv-p0.05-mean-64-42-2560.pt \
  --save work/mia-4096
```
