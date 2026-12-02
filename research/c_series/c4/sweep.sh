#!/bin/bash
# C4 sweep; one JSON line per configuration
for m in iid biased reverse; do for e in 0.01 0.05; do for gd in B CB M; do
  python3 ../research/c_series/c4/c4_verify.py kuhn 1500 $gd $m $e; done; done; done
for m in iid biased reverse; do for e in 0.005 0.02; do for gd in B CB; do
  python3 ../research/c_series/c4/c4_verify.py leduc 600 $gd $m $e; done; done; done
