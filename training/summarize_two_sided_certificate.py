# SPDX-License-Identifier: BSL-1.0
"""Work-capped outcomes and passive plan-stability diagnostics."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

from verify_strategic_proposals import TOL

CAPS = (.25,.5,1,2,4,8)


def diagnostics(transitions):
    def ratio(a,b):
        return a/b if b else None
    def relevant(row):
        direction = row['direction']
        return max(row[k] for k in ('upper_actual','lower_actual')
                   if direction=='both' or k==('upper_actual' if direction=='accept' else 'lower_actual'))
    n = len(transitions)
    work = sum(t['work'] for t in transitions)
    wasted = [t for t in transitions if relevant(t)<=TOL]
    agreement = [t['agreement'] for t in transitions if t['agreement'] is not None]
    result = dict(expansions=n,expansion_work=work,
                  mean_agreement=mean(agreement) if agreement else None,
                  no_progress_work_fraction=ratio(sum(t['work'] for t in wasted),work),
                  no_progress_seconds=sum(t['seconds'] for t in wasted),
                  total_expansion_seconds=sum(t['seconds'] for t in transitions),
                  scan_fraction=ratio(sum(t['scans'] for t in transitions),work),
                  influence_fraction=ratio(sum(t['influence_queries']+t['maintenance']
                                               for t in transitions),work))
    for endpoint in ('upper','lower'):
        positives = [t for t in transitions if t[endpoint+'_prediction']>TOL]
        realized = sum(t[endpoint+'_actual'] for t in positives)
        predicted = sum(t[endpoint+'_prediction'] for t in positives)
        result[endpoint] = dict(switches_per_expansion=ratio(sum(t[endpoint+'_switch'] for t in transitions),n),
             reactivation_frequency=ratio(sum(t['reactivated_'+endpoint]>0 for t in transitions),n),
             positive_prediction_count=len(positives),
             realized_if_positive=ratio(realized,predicted),
             zero_prediction_positive_actual=sum(t[endpoint+'_prediction']<=TOL and
                                                 t[endpoint+'_actual']>TOL for t in transitions),
             positive_prediction_no_progress=sum(t[endpoint+'_actual']<=TOL for t in positives))
    return result


def summarize(report):
    result = {}
    for game,data in report.items():
        rows = data['rows']
        setup = data['setup']
        anchors = sum(a['work']+a['gap_work'] for a in setup['anchors'])
        amortized = (anchors+setup['graph_entries'])/len(rows)
        controls = dict(exact_work=sum(r['full_work'] for r in rows),
                        exact_seconds=sum(r['full_seconds'] for r in rows),
                        cached_seconds=sum(r['sparse']['seconds'] for r in rows),
                        cached_work=sum(r['sparse']['work'] for r in rows)+anchors+setup['graph_entries']+setup['index_entries'],
                        offline_table_work=sum(r['oracle_generation_work'] for r in rows),
                        offline_table_seconds=sum(r['oracle_generation_seconds'] for r in rows),
                        movement_work=sum(r['movement_work'] for r in rows),
                        anchor_bytes=sum(a['bytes']+a['gap_bytes'] for a in setup['anchors']))
        tags = {}
        for tag in rows[0]['frontiers']:
            movement = tag.startswith('movement-scan/')
            modes = [row['frontiers'][tag] for row in rows]
            stats = dict(caps={},online_seconds=sum(m['seconds'] for m in modes),
                         sampled_transient_bytes= data['sampled_transient_peaks'][tag])
            for cap in CAPS:
                used = []
                first_decisions = []
                transitions = []
                for row,mode in zip(rows,modes):
                    prep = amortized+(row['movement_work'] if movement else 0)
                    prefix = [(step[0]+prep,*step[1:])
                              for step in mode['trace'] if step[0]+prep<=cap*row['full_work']]
                    if not prefix:
                        used.append((0,0,0.,2*setup['utility_bound'],'unresolved',0))
                        continue
                    latest = prefix[-1]
                    used.append(latest)
                    transitions.extend(mode['transitions'][:len(prefix)-1])
                    if latest[4]!='unresolved':
                        first_decisions.append(latest[0]/row['full_work'])
                decisions = [x[4] for x in used]
                work = sum(x[0] for x in used)
                gain = sum(max(-r['delta']/2,0.) for r,d in zip(rows,decisions) if d=='admit')
                stats['caps'][cap] = dict(width=mean(x[3]-x[2] for x in used),
                    admits=decisions.count('admit'),rejects=decisions.count('reject'),
                    unresolved=decisions.count('unresolved'),work=work,useful=gain,
                    useful_per_work=gain/work if work else 0.,
                    median_decisive_work_ratio=median(first_decisions) if first_decisions else None,
                    expanded=diagnostics(transitions))
            tags[tag] = stats
        result[game] = dict(controls=controls,tags=tags)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('raw',type=Path)
    print(json.dumps(summarize(json.loads(p.parse_args().raw.read_text())),indent=2))
