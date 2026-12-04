# SPDX-License-Identifier: BSL-1.0
"""Drive LD4 tiny-admission C/D/E arms from the selected B pair (G2 completion campaign).

usage: ld4c_drive.py ROOT ARM SEED   (ARM names a config in ARMS)"""
import sys
from pathlib import Path
from statistics import median
from calibration_state import CONTEXTS, load, verified, write
from calibrate_ld4 import CONFIG
import ld4_tiny, ld4_tiny_v2

ARMS = {
    'C-repro': dict(CONFIG),                                   # the archived ld6-transfer-v1 C, unchanged
    'C-v2repro': dict(CONFIG, runner='v2'),
    'C-plainbelief': dict(CONFIG, runner='v2', belief_route='original'),
    'C-plainpolicy': dict(CONFIG, runner='v2', policy_weight='plain'),
    'C-lr16': dict(CONFIG, runner='v2', lr_clock='x16'),
    'C-dual': dict(CONFIG, runner='v2', dual_obs1=True),
    'C-dual-lr16': dict(CONFIG, runner='v2', dual_obs1=True, lr_clock='x16'),
    'C-lp1': dict(CONFIG, runner='v2', learned_policy=1.),
    'C-lp1-lr16': dict(CONFIG, runner='v2', learned_policy=1., lr_clock='x16'),
    'D-tiny': dict(CONFIG, parent_record='C-selected.json'),           # ld6-transfer-v1 D, unchanged, from C-lp1
    'C-lr16-b4': dict(CONFIG, runner='v2', lr_clock='x16', belief_scale=4.),
    'C-lr16-b16': dict(CONFIG, runner='v2', lr_clock='x16', belief_scale=16.),
    'D-v2repro': dict(CONFIG, runner='v2', parent_record='C-selected.json'),
    'D-lp1': dict(CONFIG, runner='v2', learned_policy=1., parent_record='C-selected.json'),
    'D-lr16': dict(CONFIG, runner='v2', lr_clock='x16', parent_record='C-selected.json'),
    'D-lp4': dict(CONFIG, runner='v2', learned_policy=4., parent_record='C-selected.json'),
    'E-lp4': dict(CONFIG, runner='v2', learned_policy=4., parent_record='D-selected.json'),
    'C-ld6-v2': dict(CONFIG, game='ld6', runner='v2'),
    'C-ld6-lp4': dict(CONFIG, game='ld6', runner='v2', learned_policy=4.),
}

def main():
    root, arm, seed = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    stage = arm[0]
    cfg = ARMS[arm]
    prior = load(root/cfg.get('parent_record', 'B-selected.json'))
    parent = verified(root, prior['seeds'][str(seed)]['checkpoint'])
    folder = root/arm/str(seed)
    r, rows = (ld4_tiny_v2 if cfg.get('runner')=='v2' else ld4_tiny).run_tiny(cfg, stage, seed, folder, root, parent,
                                dict(seed=seed, config=cfg, parent=prior['seeds'][str(seed)]['checkpoint']))
    r.update(endpoint={k: rows[-1][k]*1000 for k in CONTEXTS},
             window_max={k: max(x[k] for x in rows)*1000 for k in CONTEXTS},
             window_median={k: median(x[k] for x in rows)*1000 for k in CONTEXTS},
             accepted=sum(x['accepted'] for x in rows), fits=len(rows),
             playing_adam_steps=rows[-1]['adam_steps'], proposal_adam_steps=rows[-1]['proposal_adam_steps'],
             teacher_rounds=rows[-1]['rounds'], elapsed_s=sum(x['elapsed_s'] for x in rows))
    write(folder/'summary.json', r)
    print(arm, seed, r['accepted'], r['window_max'], flush=True)

if __name__ == '__main__':
    main()
