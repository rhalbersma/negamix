# SPDX-License-Identifier: BSL-1.0
"""Recover the approved provisional Phase A endpoints from the frozen #104 packs."""
import argparse
import gzip
from io import BytesIO
from pathlib import Path
import subprocess
from zipfile import ZipFile

from calibration_state import SEEDS, START, component, load, write
from pack_capacity_checkpoints import read

REVISION = '10eac0a71030521668000b6a08fa6c85b6a7c641'
BUDGET = {'kuhn':128,'kuhn13':128,'lp13':64,'ld6':32}


def prepare(repo, output, names):
    manifest = output / 'manifest.json'
    result = load(manifest) if manifest.exists() else {}
    for game in names:
        acc,hidden,form,arm = START[game]
        entries = {}
        for seed in SEEDS:
            fit = BUDGET[game]
            ref = f'results/nnue-capacity/checkpoints/{game}-{form}-{arm}-{acc}-{hidden}-{seed}-A-f{fit:06d}.zip'
            source = subprocess.check_output(['git','-C',str(repo),'show',f'{REVISION}:{ref}'])
            (_, tensors), = read(BytesIO(source),f'/A/{fit:06d}.pt.gz')
            target = output/game/f'{seed}.pt.gz'
            target.parent.mkdir(parents=True,exist_ok=True)
            buffer = BytesIO()
            with ZipFile(buffer,'w') as archive:
                for key,value in tensors.items():
                    archive.writestr(key,value)
            with target.open('wb') as file:
                with gzip.GzipFile(filename='', fileobj=file, mode='wb', mtime=0, compresslevel=3) as stream:
                    stream.write(buffer.getbuffer())
            entries[str(seed)] = dict(component(target,output),source=ref,fit=fit)
        result[game] = dict(revision=REVISION,recipe=[acc,hidden,form,arm],checkpoints=entries)
    write(manifest, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--game', choices=tuple(BUDGET), nargs='+', default=tuple(BUDGET))
    args = parser.parse_args()
    prepare(args.repo,args.output,args.game)


if __name__ == '__main__':
    main()
