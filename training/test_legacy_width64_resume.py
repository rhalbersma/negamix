"""Verify an archived width-64 continuation without modifying it. SPDX-License-Identifier: BSL-1.0."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch

from neural_restart_audit import digest


def mirror(source, target, epoch):
    target.mkdir()
    names = ['resume.pt', 'results.json']
    names += [f'league_{e}.npz' for e in range(epoch+1)]
    names += [f'epoch_{epoch}.pt']
    for name in names:
        dest = source/name
        if not dest.is_file():
            raise FileNotFoundError(dest)
        (target/name).symlink_to(dest)


def compare(left, right, name='checkpoint'):
    if isinstance(left, torch.Tensor):
        if not torch.equal(left, right):
            raise AssertionError(f'{name} diverged')
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right, err_msg=name)
    elif isinstance(left, dict):
        assert left.keys()==right.keys(),name
        for k in left:
            compare(left[k],right[k],f'{name}.{k}')
    elif isinstance(left, (tuple,list)):
        assert len(left)==len(right),name
        for i,(u,v) in enumerate(zip(left,right)):
            compare(u,v,f'{name}[{i}]')
    else:
        assert left==right,name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True, type=Path)
    parser.add_argument('--temp-base',type=Path)
    args = parser.parse_args()
    source = args.archive.resolve()
    state = torch.load(source/'resume.pt',map_location='cpu',weights_only=False)
    epoch = state['epoch']
    config = state['config']
    hashes = {name:digest(source/name) for name in
              ('resume.pt','results.json',f'epoch_{epoch}.pt',f'league_{epoch}.npz')}
    trainer = Path(__file__).with_name('neural_wide.py')
    command = [sys.executable,str(trainer),'--resume','--nash',str(source/'nash_16.npz')]
    for flag in ('width','weight','seed','eta','tau_half_life','tau_anneal_start'):
        if flag in config:
            command.extend(['--'+flag.replace('_','-'),str(config[flag])])
    clock = perf_counter()
    with TemporaryDirectory(dir=args.temp_base,prefix='legacy-w64-') as name:
        root = Path(name)
        continuous,split = root/'continuous',root/'split'
        mirror(source,continuous,epoch)
        mirror(source,split,epoch)
        logs = []
        for target,limit in ((continuous,epoch+2),(split,epoch+1),(split,epoch+2)):
            out = subprocess.run([*command,'--output',str(target),'--epochs',str(limit)],
                                 stdout=subprocess.PIPE,text=True,check=True)
            logs.append(out.stdout.splitlines()[-1])
        a,b = [torch.load(r/'resume.pt',map_location='cpu',weights_only=False)
               for r in (continuous,split)]
        compare(a,b)
        assert a['epoch']==epoch+2
        snapshots = [torch.load(r/f'epoch_{epoch+2}.pt',map_location='cpu',weights_only=True)
                     for r in (continuous,split)]
        compare(*snapshots,'evaluated model')
        records = [json.loads((r/'results.json').read_text())[-1] for r in (continuous,split)]
        metrics = ('ivey','nash_loss','belief_kl','uniform_history_belief_kl','league')
        compare(*[{k:r[k] for k in metrics} for r in records],'evaluation')
        assert all(digest(source/k)==v for k,v in hashes.items())
        print(json.dumps(dict(source_epoch=epoch,final_epoch=epoch+2,
                              steps_per_epoch=config['updates'],both_resume_states_identical=True,
                              evaluation_identical=True,archive_hashes_unchanged=True,
                              final_exploit_micro_bb=records[0]['ivey']*1000,
                              seconds=perf_counter()-clock,trainer_final_lines=logs),
                         separators=(',',':')))


if __name__=='__main__':
    main()
