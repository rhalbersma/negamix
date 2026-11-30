"""Summarize the contiguous-cache and bounded-factor controls. SPDX-License-Identifier: BSL-1.0."""

import argparse
import json
from pathlib import Path
from statistics import median

from report_generic_negamix import gain, measured_win, read_lines, short


def summary(original, refined, factors):
    result=dict(games=[],factors=[],nash={})
    for game in ('kuhn','leduc'):
        raw=read_lines(original/f'{game}-search.jsonl.gz')
        fast=read_lines(refined/f'{game}-search.jsonl.gz')
        keys=('optimizer','seed','stage','kind','depth','budget','warm','method')
        key=lambda r:tuple(r[k] for k in keys)
        assert sorted(map(key,raw))==sorted(map(key,fast))
        final=lambda values:[r for r in values if r['stage']=='frozen-final' and r['kind']=='average']
        configurations={}
        for r in final(fast):
            g=tuple(r[k] for k in ('optimizer','depth','budget','warm','method'))
            configurations.setdefault(g,[]).append(r)
        replicated=[list(k) for k,v in configurations.items() if all(measured_win(r) for r in v)]
        result['games'].append(dict(
            game=game,configurations=len(fast),
            original_wins=sum(measured_win(r) for r in raw),
            refined_wins=sum(measured_win(r) for r in fast),
            original_final_wins=sum(measured_win(r) for r in final(raw)),
            refined_final_wins=sum(measured_win(r) for r in final(fast)),
            refined_final_shallow_wins=sum(measured_win(r) and not r['full_depth'] for r in final(fast)),
            original_setup_seconds=median(r['setup_seconds'] for r in final(raw)),
            refined_setup_seconds=median(r['setup_seconds'] for r in final(fast)),
            repeated_final_configurations=replicated,
            final_winners=[short(r) for r in final(fast) if measured_win(r)]))
        exact=[r for r in fast if r['stage'].startswith('nash')]
        result['nash'][game]=dict(cases=len(exact),worst=max(r['deployed_micro'] for r in exact))
    factor_rows=read_lines(factors)
    for game in ('kuhn','leduc'):
        for method,arg in (('sparse',1e-4),('linear',1),('linear',4),('linear',16)):
            x=[r for r in factor_rows if (r['game'],r['model'],r['param'])==(game,method,arg)]
            result['factors'].append(dict(game=game,model=method,parameter=arg,cases=len(x),
                                          accepted=sum(r['accepted'] for r in x),
                                          safe=sum(r['safe'] for r in x),
                                          false_accepts=sum(r['accepted'] and not r['safe'] for r in x),
                                          material_safe_rays=sum(r.get('source')=='certified-ray'
                                                                 and r.get('material_gain',False) for r in x),
                                          accepted_material_rays=sum(r.get('source')=='certified-ray'
                                                                     and r.get('material_gain',False)
                                                                     and r['accepted'] for r in x),
                                          median_bound=median(r['residual_bound'] for r in x),
                                          median_storage_bytes=median(r['bytes'] for r in x),
                                          median_fit_seconds=median(r['preprocessing_seconds'] for r in x),
                                          median_inference_seconds=median(r['online_seconds'] for r in x)))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original',type=Path,required=True)
    parser.add_argument('--refined',type=Path,required=True)
    parser.add_argument('--factors',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps(summary(args.original,args.refined,args.factors),
                                      indent=2,allow_nan=False)+'\n')
