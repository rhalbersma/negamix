# SPDX-License-Identifier: BSL-1.0
"""Select only sustained LD4 Phase B repairs and continue the gated ladder."""
import copy,gzip,json,os,subprocess,sys
from pathlib import Path
from statistics import median
from calibration_state import CONTEXTS,load,verified,write
try:
    from late_ld4 import ROOT,PREFIX,BRANCH,phase,publish,read,api,upload
except ModuleNotFoundError:
    from continue_ld4 import ROOT,PREFIX,BRANCH,phase,publish,read,api,upload

def archive(record,state):
    head=api(f'git/ref/heads/{BRANCH}')['object']['sha']
    matrix=read(f'{PREFIX}/matrix.json',head)
    files={}
    for folder in sorted(p for p in ROOT.glob('B-*') if p.is_dir()):
        for p in folder.iterdir():
            if not (p/'summary.json').exists():
                continue
            prefix=f'{PREFIX}/late/{folder.name}/{p.name}'
            files[f'{prefix}/summary.json']=(p/'summary.json').read_bytes()
            files[f'{prefix}/resume.pt.gz']=(p/'resume.pt.gz').read_bytes()
            files[f'{prefix}/fits.jsonl.gz']=gzip.compress(
                b''.join(json.dumps(load(t),separators=(',',':')).encode()+b'\n'
                         for t in sorted(p.glob('fit-*.json'))),mtime=0)
    matrix['B']=record
    matrix['C']={'status':'Ready' if record['status']=='Certified' else 'Blocked'}
    files[f'{PREFIX}/matrix.json']=json.dumps(matrix,indent=2).encode()
    files[f'{PREFIX}/late/state.json']=json.dumps(state,indent=2).encode()
    for f in ('continue_ld4.py','finish_ld4.py','dual_ld4_b.py','audit_ld4_transition.py'):
        alias={'continue_ld4.py':'late_ld4.py','audit_ld4_transition.py':'transition_ld4.py'}.get(f,f)
        files[f'training/{f}']=(Path(__file__).parent/alias).read_bytes()
    src=api('contents/results/calibration/dice/dashboard.md?ref=7fd50a1')
    import base64
    lines=base64.b64decode(src['content']).decode().splitlines()
    ix=next(i for i,v in enumerate(lines) if v.startswith('| Mia |'))
    lines.insert(ix+1,'| LD4 | '+' | '.join(matrix[k]['status'] for k in ('G0','G1','A','B','C','D','E'))+' | Pending evaluation |')
    lines.extend(['','LD4 phase evidence and checkpoint hashes are in [the LD4 matrix](matrix.json).'])
    files[f'{PREFIX}/dashboard.md']='\n'.join(lines).replace('(ld6/','(../dice/ld6/').replace('(mia/','(../dice/mia/').encode()
    tree0=api(f'git/commits/{head}')['tree']['sha']
    tree=api('git/trees',dict(base_tree=tree0,tree=[dict(path=k,mode='100644',type='blob',sha=upload(b)) for k,b in files.items()]))
    new=api('git/commits',dict(message='Archive matched LD4 Phase B continuation controls',tree=tree['sha'],parents=[head]))['sha']
    api(f'git/refs/heads/{BRANCH}',dict(sha=new,force=False),method='PATCH')
    print(new,flush=True)

def main():
    if (ROOT/'B-selected.json').exists():
        result=load(ROOT/'B-selected.json')
    else:
        baseline=load(ROOT/'B'/'result.json')
        assert baseline['status']=='Failed gate'
        result=copy.deepcopy(baseline)
        result['baseline']=baseline
        result['selected_recipes']={}
        for s,record in baseline['seeds'].items():
            if baseline['paired']['seeds'][s]['passed']:
                result['selected_recipes'][s]='baseline'
                continue
            arms=[(label,load(ROOT/f'B-{label}'/s/'summary.json')) for label in ('same','dual')]
            rec=dict(arms)
            # Preserve the unchanged recipe when it already has a passing endpoint.
            candidates=[(label,r) for label,r in arms if max(r['endpoint'].values())<1]
            if not candidates:
                continue
            label,r=candidates[0]
            subprocess.run([sys.executable,str(Path(__file__).parent/'dual_ld4_b.py'),
                            '--seed',s,'--arm',label,'--fits','40'],check=True)
            repair=load(ROOT/f'B-{label}'/s/'summary.json')
            if not repair['gate']['passed']:
                continue
            result['selected_recipes'][s]=label
            rows=[load(p) for p in sorted((ROOT/f'B-{label}'/s).glob('fit-*.json'))]
            last=rows[-1]
            result['seeds'][s].update(repair,playing_adam_steps=last['adam_steps'],
                proposal_adam_steps=last['proposal_adam_steps'],teacher_rounds=last['rounds'])
        result['status']='Certified' if len(result['selected_recipes'])==2 else 'Failed gate'
        write(ROOT/'B-selected.json',result)
    if result['status']=='Certified':
        result['paired']={'passed':True,'seeds':{
            s:(result['baseline']['paired']['seeds'][s] if kind=='baseline' else result['seeds'][s]['gate'])
            for s,kind in result['selected_recipes'].items()}}
    state=dict(phase='B',status=result['status'],recipe='selected moving-teacher continuation',
               checkpoint_hashes={s:r['checkpoint']['sha256'] for s,r in result['seeds'].items()},
               next_command='python training/finish_ld4.py',
               hypotheses=[] if result['status']=='Certified' else ['range-transfer repair did not certify both seeds'])
    archive(result,state)
    if result['status']!='Certified':
        return
    teacher=ROOT/'pdcfr+'/'final.npz'
    for stage in 'CDE':
        parents={int(s):verified(ROOT,r['checkpoint']) for s,r in result['seeds'].items()}
        result=phase(ROOT,stage,teacher,result,parents,2)
        publish(stage,copy.deepcopy(result),dict(phase=stage,status=result['status'],recipe='ld6-transfer-v1',
                                                hypotheses=[],next_command='python training/finish_ld4.py'))
        if result['status']!='Certified':
            break

if __name__=='__main__':
    main()
