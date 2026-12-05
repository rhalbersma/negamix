# SPDX-License-Identifier: BSL-1.0
"""Markdown tables from bench_retained.jsonl (S10d'.1 overhead, pruning disabled)."""
import json
import sys
from pathlib import Path

rows = [json.loads(line) for line in Path(sys.argv[1] if len(sys.argv) > 1 else
                                          Path(__file__).with_name('bench_retained.jsonl')).read_text().splitlines()]
for scope in ('round', 'update'):
    print(f'\n| game | schedule | A ns/{scope} median [min, max] | C ns/{scope} median [min, max] | C/A median [min, max] |')
    print('|---|---|---|---|---|')
    for r in rows:
        if r['scope'] != scope:
            continue
        a, c, q = r['control_ns'], r['retained_ns'], r['ratio']
        print(f"| {r['game']} | {r['schedule']} | {a['median']:.0f} [{a['min']:.0f}, {a['max']:.0f}] | "
              f"{c['median']:.0f} [{c['min']:.0f}, {c['max']:.0f}] | "
              f"{q['median']:.3f} [{q['min']:.3f}, {q['max']:.3f}] |")
