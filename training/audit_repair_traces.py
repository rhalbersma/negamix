"""Audit immediate deployment yield in the two archived trace schemas. BSL-1.0."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codex',type=Path,required=True)
    parser.add_argument('--claude',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    groups=defaultdict(list)
    with args.codex.open() as stream:
        for r in csv.DictReader(stream):
            groups[('PR51 complete strategy',r['method'])].append((
                float(r['deployed_gain']),float(r['elapsed_increment']),
                float(r['certification_seconds'])))
    with gzip.open(args.claude,'rt') as stream:
        for r in map(json.loads,stream):
            for op in r['records']:
                old=op.get('state',{}).get('oracle',{}).get('deployed')
                new=op.get('oracle',{}).get('deployed')
                if old is None or new is None:
                    continue
                total=sum(op['cost'].values())
                cert=sum(v for k,v in op['cost'].items() if k.startswith('cert'))
                groups[('PR37 pinned-root loss',op['op'])].append((old-new,total,cert))
    with args.output.open('w',newline='') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(['source','operation','records','fraction_gain_gt_1micro',
                         'cost_fraction_without_immediate_1micro_gain','verification_cost_fraction',
                         'cost_units'])
        for (src,name),data in sorted(groups.items()):
            costs=sum(b for _,b,_ in data)
            writer.writerow([src,name,len(data),sum(a>1e-6 for a,_,_ in data)/len(data),
                             sum(b for a,b,_ in data if a<=1e-6)/costs if costs else '',
                             sum(c for _,_,c in data)/costs if costs else '',
                             'seconds' if src.startswith('PR51') else 'node visits'])


if __name__=='__main__':
    main()
