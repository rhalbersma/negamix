"""Compare policy-conditioned inference within native SoG. SPDX-License-Identifier: BSL-1.0."""

from argparse import ArgumentParser
from multiprocessing import get_context
from pathlib import Path

from evaluate_sog_belief import run_context
from witness_sog_policy_belief import HEADS


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    opt = parser.parse_args()
    opt.output.mkdir(parents=True, exist_ok=True)
    for context in ('A', 'D', 'E', 'H', 'L'):
        worker = get_context('fork').Process(target=run_context, args=(context, (512,), HEADS, opt.output))
        worker.start()
        worker.join()
        if worker.exitcode:
            raise SystemExit(f'context {context} failed ({worker.exitcode})')


if __name__ == '__main__':
    main()
