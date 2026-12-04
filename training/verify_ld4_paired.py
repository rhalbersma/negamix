# SPDX-License-Identifier: BSL-1.0
"""Verify the unchanged LD4 seed-42 predecessor for the repaired seed pair."""
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path
import sys
import torch

from calibration_state import CONTEXTS, window_result, write
from nnue_capacity_ladder import make_run
from nnue_loop import Experiment, snapshot_targets
from repair_ld4_a import Ref, deployment, TARGET

root=Path(sys.argv[1])
torch.set_num_threads(1)
path=root/'seed42.pt.gz'
sha='b737df31edf2ed144863fcda79ebcee453fdc7093ef19139eb0c98e17b34969b'
assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
with gzip.open(root/'seed42-fits.jsonl.gz','rt') as stream:
    traces=[json.loads(line) for line in stream]
gate=window_result(traces,CONTEXTS,TARGET)
assert gate['passed'] and gate['first']==269 and gate['last']==300
cfg=Experiment('ld4',42,'sparse',128,adam='persistent')
run,setup=make_run('ld4',42,(256,64),'negamix','equal',cfg)
run.setup=run.fitter.setup=replace(setup,phase='A',freeze_teacher=True)
run.restore(path)
snapshot=snapshot_targets(run.game,run.snapshot_policy(),run.setup.tremble,run.setup)
values,_=deployment(run,snapshot,Ref(run.game))
error=max(abs(traces[-1][k]-values[k][3]) for k in CONTEXTS)
assert error<2e-13
write(root/'replay-seed42.json',dict(seed=42,window=gate,checkpoint_sha256=sha,
      exact={k:values[k][3] for k in CONTEXTS},max_difference=error))
