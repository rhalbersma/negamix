# SPDX-License-Identifier: BSL-1.0
"""Store and restore a set of trusted NNUE checkpoints with exact tensor deduplication."""
import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def pack(root, output, paths):
    index = {}
    seen = set()
    with ZipFile(output, 'w', compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for path in sorted(paths):
            members = {}
            with gzip.open(path, 'rb') as stream, ZipFile(BytesIO(stream.read())) as checkpoint:
                for name in checkpoint.namelist():
                    payload = checkpoint.read(name)
                    digest = sha256(payload).hexdigest()
                    if digest not in seen:
                        archive.writestr(digest, payload)
                        seen.add(digest)
                    members[name] = digest
            index[path.relative_to(root).as_posix()] = members
        archive.writestr('index.json', json.dumps(index, sort_keys=True))


def restore(source, root, phase=None):
    with ZipFile(source) as archive:
        index = json.loads(archive.read('index.json'))
        for filename, members in index.items():
            path = root/filename
            if phase is not None and path.parent.name != phase:
                continue
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError(f'path outside destination: {filename}')
            path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint = BytesIO()
            with ZipFile(checkpoint, 'w') as stream:
                for name, digest in members.items():
                    payload = archive.read(digest)
                    if sha256(payload).hexdigest() != digest:
                        raise ValueError(f'checksum mismatch: {filename} {name}')
                    stream.writestr(name, payload)
            temporary = path.with_suffix('.tmp')
            with gzip.open(temporary, 'wb', compresslevel=3) as stream:
                stream.write(checkpoint.getbuffer())
            temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('pack', 'restore'))
    parser.add_argument('root', type=Path)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--paths', type=Path, nargs='*')
    parser.add_argument('--phase', choices=tuple('ABCDE'), help='Restore only this phase')
    args = parser.parse_args()
    if args.mode == 'pack':
        pack(args.root, args.archive, args.paths or list(args.root.rglob('*.pt.gz')))
    else:
        restore(args.archive, args.root, args.phase)


if __name__ == '__main__':
    main()
