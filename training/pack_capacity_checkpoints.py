# SPDX-License-Identifier: BSL-1.0
"""Lossless archive of one checkpoint trajectory using byte-delta compression."""
import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile
from zlib import compress, decompress

import numpy as np


def xor_bytes(a, b):
    return np.bitwise_xor(np.frombuffer(a, dtype=np.uint8), np.frombuffer(b, dtype=np.uint8)).tobytes()


def checkpoint(path):
    with gzip.open(path, 'rb') as raw, ZipFile(BytesIO(raw.read())) as archive:
        return {k: archive.read(k) for k in archive.namelist()}


def pack(root, output, paths):
    previous, seen, index = {}, {}, {}
    with ZipFile(output, 'w') as archive:
        for path in sorted(paths):
            name = path.relative_to(root).as_posix()
            index[name] = {}
            for key, payload in checkpoint(path).items():
                digest = sha256(payload).hexdigest()
                if digest not in seen:
                    encoded = compress(payload, 6)
                    reference = previous.get(key)
                    base = None
                    if reference is not None and len(reference[1]) == len(payload):
                        delta = compress(xor_bytes(payload, reference[1]), 6)
                        if len(delta) < len(encoded):
                            encoded, base = delta, reference[0]
                    archive.writestr(digest, encoded)
                    seen[digest] = base
                index[name][key] = digest
                previous[key] = (digest, payload)
        archive.writestr('index.json', json.dumps(dict(files=index, bases=seen)))


def read(source, selected=None):
    with ZipFile(source) as archive:
        index = json.loads(archive.read('index.json'))
        known = {}
        def payload(digest):
            if digest not in known:
                data = decompress(archive.read(digest))
                base = index['bases'][digest]
                if base is not None:
                    data = xor_bytes(data, payload(base))
                if sha256(data).hexdigest() != digest:
                    raise ValueError(f'corrupt checkpoint tensor {digest}')
                known[digest] = data
            return known[digest]
        for name, keys in index['files'].items():
            if selected is None or name.endswith(selected):
                yield name, {key: payload(digest) for key, digest in keys.items()}


def restore(source, root, selected=None):
    for name, data in read(source, selected):
        target = root/name
        if not target.resolve().is_relative_to(root.resolve()):
            raise ValueError(f'invalid checkpoint target {name}')
        target.parent.mkdir(parents=True, exist_ok=True)
        buffer = BytesIO()
        with ZipFile(buffer, 'w') as archive:
            for key, value in data.items():
                archive.writestr(key, value)
        temp = target.with_suffix('.tmp')
        with gzip.open(temp, 'wb', compresslevel=3) as out:
            out.write(buffer.getbuffer())
        temp.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('pack', 'restore'))
    parser.add_argument('root', type=Path)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--suffix')
    args = parser.parse_args()
    if args.mode == 'pack':
        pack(args.root, args.archive, args.root.rglob('*.pt.gz'))
    else:
        restore(args.archive, args.root, args.suffix)


if __name__ == '__main__':
    main()
