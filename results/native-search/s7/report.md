# S7 results

## S7a: search-context dataset

| Game | Cut | Split | Kind | Contexts | Rejected / checked (S6 network) | Target residual gap q50 / max | Unreached (gap undefined) | Max target iterations | LD6 obs 2/4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ld6 | d2 | train | equilibrium | 5 | - | 2.9e-06 / 4.8e-06 | 0 | 128 | 1 |
| ld6 | d2 | train | search | 640 | 70/320 | 2.9e-06 / 4.8e-06 | 22 | 8192 | 128 |
| ld6 | d2 | train | rare-tiny | 79 | - | 2.4e-06 / 5.1e-06 | 1 | 8192 | 16 |
| ld6 | d2 | train | rare-zero | 79 | - | 2.4e-06 / 5.1e-06 | 5 | 8192 | 16 |
| ld6 | d2 | train | forced | 128 | - | 2.9e-06 / 2.9e-06 | 0 | 128 | 128 |
| ld6 | d2 | heldout | search | 640 | 85/320 | 2.9e-06 / 4.8e-06 | 24 | 8192 | 128 |
| ld6 | d2 | heldout | rare-tiny | 77 | - | 2.9e-06 / 5.1e-06 | 2 | 8192 | 15 |
| ld6 | d2 | heldout | rare-zero | 79 | - | 2.3e-06 / 5.1e-06 | 3 | 8192 | 16 |
| ld6 | d2 | heldout | forced | 128 | - | 2.9e-06 / 2.9e-06 | 0 | 128 | 128 |
| ld6 | d2 | test | perturbed | 80 | - | 1.7e-06 / 1.6e-05 | 0 | 8192 | 16 |
| ld6 | d2 | test | dirichlet | 80 | - | 1.0e-06 / 9.9e-06 | 0 | 3520 | 16 |
| ld6 | d2 | benchmark | search | 640 | 73/320 | 2.9e-06 / 4.8e-06 | 8 | 8192 | 128 |
| ld6 | d2 | benchmark | rare-tiny | 78 | - | 2.9e-06 / 5.1e-06 | 0 | 128 | 16 |
| ld6 | d2 | benchmark | rare-zero | 80 | - | 2.3e-06 / 5.1e-06 | 2 | 8192 | 16 |
| ld6 | d2 | benchmark | forced | 128 | - | 2.9e-06 / 2.9e-06 | 0 | 128 | 128 |
| ld6 | d4 | train | equilibrium | 10 | - | 3.5e-09 / 1.8e-06 | 0 | 96 | 1 |
| ld6 | d4 | train | search | 1280 | 269/640 | 3.5e-09 / 1.8e-06 | 414 | 8192 | 128 |
| ld6 | d4 | train | rare-tiny | 132 | - | 3.5e-09 / 3.7e-06 | 34 | 8192 | - |
| ld6 | d4 | train | rare-zero | 123 | - | 3.5e-09 / 4.3e-06 | 30 | 8192 | - |
| ld6 | d4 | train | forced | 128 | - | 1.8e-06 / 1.8e-06 | 0 | 96 | 128 |
| ld6 | d4 | heldout | search | 1280 | 285/640 | 3.5e-09 / 1.8e-06 | 432 | 8192 | 128 |
| ld6 | d4 | heldout | rare-tiny | 121 | - | 3.5e-09 / 4.8e-09 | 27 | 8192 | - |
| ld6 | d4 | heldout | rare-zero | 128 | - | 3.5e-09 / 1.6e-08 | 37 | 8192 | - |
| ld6 | d4 | heldout | forced | 128 | - | 1.8e-06 / 1.8e-06 | 4 | 8192 | 128 |
| ld6 | d4 | test | perturbed | 160 | - | 4.0e-09 / 9.4e-06 | 38 | 8192 | 32 |
| ld6 | d4 | test | dirichlet | 160 | - | 3.5e-09 / 1.0e-05 | 0 | 1856 | 32 |
| ld6 | d4 | benchmark | search | 1280 | 277/640 | 3.5e-09 / 1.8e-06 | 426 | 8192 | 128 |
| ld6 | d4 | benchmark | rare-tiny | 128 | - | 3.5e-09 / 4.4e-06 | 32 | 8192 | - |
| ld6 | d4 | benchmark | rare-zero | 124 | - | 3.5e-09 / 4.6e-06 | 29 | 8192 | - |
| ld6 | d4 | benchmark | forced | 128 | - | 1.8e-06 / 1.8e-06 | 0 | 96 | 128 |
| leduc | d2 | train | equilibrium | 8 | - | 9.0e-06 / 1.0e-05 | 0 | 8000 | - |
| leduc | d2 | train | search | 704 | 308/352 | 8.7e-06 / 1.6e-04 | 2 | 8192 | - |
| leduc | d2 | train | rare-tiny | 88 | - | 3.8e-06 / 1.0e-05 | 0 | 4768 | - |
| leduc | d2 | train | rare-zero | 88 | - | 6.6e-06 / 1.9e-04 | 1 | 8192 | - |
| leduc | d2 | heldout | search | 704 | 319/352 | 8.3e-06 / 8.5e-05 | 8 | 8192 | - |
| leduc | d2 | heldout | rare-tiny | 88 | - | 4.4e-06 / 1.0e-05 | 0 | 2496 | - |
| leduc | d2 | heldout | rare-zero | 88 | - | 6.8e-06 / 1.4e-05 | 2 | 8192 | - |
| leduc | d2 | test | perturbed | 88 | - | 6.3e-06 / 5.0e-05 | 2 | 8192 | - |
| leduc | d2 | test | dirichlet | 88 | - | 6.7e-06 / 7.4e-05 | 0 | 8192 | - |
| leduc | d2 | benchmark | search | 704 | 308/352 | 8.4e-06 / 5.3e-05 | 16 | 8192 | - |
| leduc | d2 | benchmark | rare-tiny | 88 | - | 4.7e-06 / 1.0e-05 | 0 | 7200 | - |
| leduc | d2 | benchmark | rare-zero | 88 | - | 6.7e-06 / 9.9e-06 | 0 | 3456 | - |
| leduc | d4 | train | equilibrium | 27 | - | 2.3e-07 / 9.7e-06 | 0 | 5472 | - |
| leduc | d4 | train | search | 2376 | 987/1188 | 9.9e-07 / 1.4e-04 | 298 | 8192 | - |
| leduc | d4 | train | rare-tiny | 283 | - | 6.9e-07 / 2.0e-05 | 24 | 8192 | - |
| leduc | d4 | train | rare-zero | 285 | - | 6.7e-07 / 1.0e-05 | 55 | 8192 | - |
| leduc | d4 | heldout | search | 2376 | 984/1188 | 9.5e-07 / 5.3e-04 | 260 | 8192 | - |
| leduc | d4 | heldout | rare-tiny | 286 | - | 6.3e-07 / 2.4e-05 | 19 | 8192 | - |
| leduc | d4 | heldout | rare-zero | 280 | - | 5.5e-07 / 1.0e-05 | 37 | 8192 | - |
| leduc | d4 | test | perturbed | 297 | - | 1.1e-06 / 1.6e-04 | 32 | 8192 | - |
| leduc | d4 | test | dirichlet | 297 | - | 3.8e-06 / 5.3e-05 | 0 | 8192 | - |
| leduc | d4 | benchmark | search | 2376 | 988/1188 | 9.9e-07 / 1.5e-04 | 271 | 8192 | - |
| leduc | d4 | benchmark | rare-tiny | 286 | - | 6.7e-07 / 7.6e-05 | 27 | 8192 | - |
| leduc | d4 | benchmark | rare-zero | 288 | - | 5.9e-07 / 4.9e-05 | 62 | 8192 | - |
| leduc | d5 | train | equilibrium | 24 | - | 9.6e-09 / 1.3e-05 | 0 | 8192 | - |
| leduc | d5 | train | search | 2112 | 675/1056 | 2.3e-08 / 6.2e-05 | 210 | 8192 | - |
| leduc | d5 | train | rare-tiny | 259 | - | 1.0e-08 / 1.5e-05 | 12 | 8192 | - |
| leduc | d5 | train | rare-zero | 259 | - | 1.8e-08 / 9.9e-06 | 76 | 8192 | - |
| leduc | d5 | train | forced | 176 | - | 2.3e-06 / 2.0e-05 | 4 | 8192 | - |
| leduc | d5 | heldout | search | 2112 | 696/1056 | 2.4e-08 / 5.4e-05 | 212 | 8192 | - |
| leduc | d5 | heldout | rare-tiny | 258 | - | 1.6e-08 / 1.4e-05 | 9 | 8192 | - |
| leduc | d5 | heldout | rare-zero | 258 | - | 1.9e-08 / 1.0e-05 | 60 | 8192 | - |
| leduc | d5 | heldout | forced | 176 | - | 2.6e-06 / 9.7e-06 | 0 | 3456 | - |
| leduc | d5 | test | perturbed | 264 | - | 1.0e-06 / 9.1e-05 | 37 | 8192 | - |
| leduc | d5 | test | dirichlet | 264 | - | 1.9e-06 / 1.1e-04 | 0 | 8192 | - |
| leduc | d5 | benchmark | search | 2112 | 681/1056 | 2.4e-08 / 4.0e-05 | 204 | 8192 | - |
| leduc | d5 | benchmark | rare-tiny | 255 | - | 1.6e-08 / 1.7e-05 | 5 | 8192 | - |
| leduc | d5 | benchmark | rare-zero | 256 | - | 2.0e-08 / 9.3e-06 | 61 | 8192 | - |
| leduc | d5 | benchmark | forced | 176 | - | 2.4e-06 / 9.9e-06 | 0 | 1888 | - |
| leduc | round | train | equilibrium | 15 | - | 9.0e-06 / 4.5e-05 | 0 | 8192 | - |
| leduc | round | train | search | 1320 | 616/660 | 8.3e-06 / 3.5e-04 | 21 | 8192 | - |
| leduc | round | train | rare-tiny | 164 | - | 5.2e-06 / 2.9e-05 | 0 | 8192 | - |
| leduc | round | train | rare-zero | 163 | - | 5.3e-06 / 3.2e-05 | 3 | 8192 | - |
| leduc | round | heldout | search | 1320 | 615/660 | 8.1e-06 / 3.4e-04 | 18 | 8192 | - |
| leduc | round | heldout | rare-tiny | 164 | - | 4.9e-06 / 4.2e-05 | 3 | 8192 | - |
| leduc | round | heldout | rare-zero | 163 | - | 4.4e-06 / 1.0e-05 | 4 | 8192 | - |
| leduc | round | test | perturbed | 165 | - | 7.3e-06 / 1.0e-04 | 1 | 8192 | - |
| leduc | round | test | dirichlet | 165 | - | 8.3e-06 / 9.0e-05 | 0 | 8192 | - |
| leduc | round | benchmark | search | 1320 | 622/660 | 8.4e-06 / 2.4e-04 | 48 | 8192 | - |
| leduc | round | benchmark | rare-tiny | 166 | - | 5.2e-06 / 9.9e-06 | 4 | 8192 | - |
| leduc | round | benchmark | rare-zero | 162 | - | 4.9e-06 / 5.5e-05 | 6 | 8192 | - |

| Game, cut | File | Generation seconds |
|---|---:|---:|
| ld6 d2 | 1.7 MiB | 6309 |
| ld6 d4 | 1.6 MiB | 4692 |
| leduc d2 | 1007.5 KiB | 93 |
| leduc d4 | 1.4 MiB | 50 |
| leduc d5 | 1.0 MiB | 25 |
| leduc round | 1.3 MiB | 68 |

