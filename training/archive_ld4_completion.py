# SPDX-License-Identifier: BSL-1.0
"""Copy LD4 completion-campaign arms from a work root into results/calibration/ld4/completion.

usage: archive_ld4_completion.py WORKROOT ARM [ARM...]   (checkpoints are kept only for --certified arms)"""
import gzip, json, shutil, sys
from pathlib import Path

DEST = Path(__file__).resolve().parent.parent/'results/calibration/ld4/completion'

def main():
    root = Path(sys.argv[1])
    certified = '--certified' in sys.argv
    for arm in [a for a in sys.argv[2:] if not a.startswith('--')]:
        for seed in ('0', '42'):
            src, dst = root/arm/seed, DEST/arm/seed
            if not src.is_dir():
                continue
            dst.mkdir(parents=True, exist_ok=True)
            rows = [json.loads(p.read_text()) for p in sorted(src.glob('fit-*.json'))]
            (dst/'fits.jsonl.gz').write_bytes(gzip.compress(
                b''.join(json.dumps(r, separators=(',', ':')).encode()+b'\n' for r in rows), mtime=0))
            for name in ('summary.json', 'input.json'):
                if (src/name).exists():
                    shutil.copy(src/name, dst/name)
            if certified:
                shutil.copy(src/'resume.pt.gz', dst/'resume.pt.gz')
    for name in ('B-selected.json', 'C-selected.json', 'D-selected.json', 'E-selected.json'):
        if (root/name).exists():
            shutil.copy(root/name, DEST/name)

if __name__ == '__main__':
    main()
