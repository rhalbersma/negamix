# SPDX-License-Identifier: BSL-1.0
"""Hold the tiny-admission trajectory fixed and isolate C-stage loss weighting."""
import sys
from pathlib import Path
from statistics import median
from calibration_state import CONTEXTS,load,verified,write
from calibrate_ld4 import CONFIG
from ld4_tiny_blend import run_tiny
from late_ld4 import ROOT

seed=int(sys.argv[1])
blend=float(sys.argv[2])
prior=load(ROOT/'B-selected.json')
parent=verified(ROOT,prior['seeds'][str(seed)]['checkpoint'])
folder=ROOT/f'C-blend-{blend}'/str(seed)
cfg=dict(CONFIG,weighted_loss_fraction=blend,recipe=f'C-tiny-weighted-fraction-{blend}')
r,rows=run_tiny(cfg,'C',seed,folder,ROOT,parent,dict(seed=seed,config=cfg,parent=prior['seeds'][str(seed)]['checkpoint']))
r.update(endpoint={k:rows[-1][k]*1000 for k in CONTEXTS},
         window_max={k:max(x[k] for x in rows)*1000 for k in CONTEXTS},
         window_median={k:median(x[k] for x in rows)*1000 for k in CONTEXTS},
         accepted=sum(x['accepted'] for x in rows),
         playing_adam_steps=rows[-1]['adam_steps'],proposal_adam_steps=rows[-1]['proposal_adam_steps'],
         teacher_rounds=rows[-1]['rounds'],elapsed_s=sum(x['elapsed_s'] for x in rows),
         playing_examples=256*128*len(rows))
write(folder/'summary.json',r)
print(seed,blend,r,flush=True)
