"""Extract only frozen Leduc CFR+ costs for a matched analytic comparison. BSL-1.0."""

from pathlib import Path
import sys
import tarfile


def main():
    source, output = map(Path, sys.argv[1:])
    output.mkdir(exist_ok=True, parents=True)
    with tarfile.open(source, 'r:gz') as archive:
        for seed in (0, 42):
            name = f'factor-leduc-cfr+-{seed}.jsonl'
            with archive.extractfile(f'factor/{name}') as stream:
                (output / name).write_bytes(stream.read())


if __name__ == '__main__':
    main()
