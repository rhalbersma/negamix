# LD6 target sensitivity at α = 1/4096

These paired diagnostics use the same certified B checkpoint for exact continuation, Played admission and Shadow admission. Each branch runs 17 exact strategic rounds with no neural fit. Differences compare the actual quantal/log-space playing-fit targets assembled after the batch. No loss, weighting, architecture, optimizer or certification threshold was changed.

| Seed | Baseline mechanism | Mean policy-target TV | Worst policy-target TV | Worst range TV | Worst joint posterior TV | B public mass at worst posterior | Mass-weighted joint posterior TV | Conditional value RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Played | 0.06408 | 0.98910 | 0.99770 | 0.99771 | 5.819e-13 | 3.694e-6 | 0.12452 |
| 0 | Shadow | 0.06408 | 0.98910 | 0.99770 | 0.99771 | 5.819e-13 | 2.661e-6 | 0.12452 |
| 42 | Played | 0.06404 | 0.99732 | 0.99721 | 0.99775 | 2.523e-17 | 2.731e-6 | 0.12484 |
| 42 | Shadow | 0.06404 | 0.99732 | 0.99721 | 0.99775 | 2.523e-17 | 2.108e-6 | 0.12484 |

The worst policy-target rows have B own reach 7.64e-9 and 7.96e-8. Positive policy support, the public-possibility mask, the defined-range mask and the value mask were unchanged. The effect is a large change in conditional targets at tiny positive reaches. Whole-game exploitability and public-mass weighting both make this effect difficult to see. The existing policy supervision includes every legal decision row, including rows with negligible reach. These measurements identify a target-side candidate for the downstream fit disturbance. They do not prove which target head causes the fitted policy to change.

The two mechanisms both preserved optimizer state at insertion. Shadow reduced several strategic update differences, while the conditional targets driving the playing fit changed by nearly the same amounts. The control provides no evidence for sustained Phase C certification.

![Exact teacher trajectory and proposal error during the batch](tiny-admission.png)

Reproduce from the recorded Phase B checkpoints with `PYTHONPATH=training python training/audit_ld6_target_sensitivity.py RUNS B_MATRIX`.
