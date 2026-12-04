# SPDX-License-Identifier: BSL-1.0
"""Summarize completed atomic expansions at common total-work budgets."""
import argparse
import json
from pathlib import Path
from statistics import mean


def summarize(report):
    result = {}
    for game,data in report.items():
        rows = data['rows']
        setup = data['setup']
        anchors = sum(a['work'] for a in setup['anchors'])
        amortized = (anchors+setup['graph_entries'])/len(rows)
        indexed = setup['index_entries']/len(rows)
        costs = dict(anchor_amortized=amortized,index_amortized=indexed)
        gaps = sum(a['gap_work'] for a in setup['anchors'])/len(rows)
        full_work = sum(r['full_work'] for r in rows)
        full_useful = sum(max(-r['delta']/2,0.) for r in rows if r['decision']=='admit')
        costs['exact_references'] = dict(full_useful=full_useful,full_work=full_work,
            full_seconds=sum(r['full_seconds'] for r in rows),
            cached_work=sum(r['sparse']['work'] for r in rows),
            cached_seconds=sum(r['sparse']['seconds'] for r in rows),
            cached_amortized_work=sum(r['sparse']['work'] for r in rows) +
                                   (amortized+indexed)*len(rows))
        for tag in rows[0]['frontiers']:
            costs[tag] = {}
            for fraction in (.25,.5,1,2,4,8):
                selected = []
                for row in rows:
                    trace = row['frontiers'][tag]['trace']
                    budget = fraction*row['full_work']
                    prep = amortized + (row['movement_work'] if tag.startswith('movement-scan/') else 0)
                    if not tag.endswith('/absolute'):
                        prep += gaps
                    trace = [(step[0]+prep,*step[1:],i) for i,step in enumerate(trace)]
                    prefix = [step for step in trace if step[0] <= budget]
                    selected.append(prefix[-1] if prefix else
                                    (0,0,0.,2*setup['utility_bound'],'unresolved',0,0))
                decisions = [x[4] for x in selected]
                used = sum(x[0] for x in selected)
                useful = sum(max(-r['delta']/2,0.) for r,d in zip(rows,decisions) if d=='admit')
                costs[tag][fraction] = dict(width=mean(x[3]-x[2] for x in selected),
                     admits=decisions.count('admit'), rejects=decisions.count('reject'),
                     unresolved=decisions.count('unresolved'),work=used,useful=useful,
                     useful_per_work=useful/used if used else 0.,
                     visits=sum(x[1] for x in selected),expansions=sum(x[6] for x in selected))
        result[game] = costs
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    print(json.dumps(summarize(json.loads(p.parse_args().raw.read_text())),indent=2))
