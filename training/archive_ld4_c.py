# SPDX-License-Identifier: BSL-1.0
"""Archive the C diagnostics. Continue only from a new paired passing window."""
import copy,gzip,json,sys
from pathlib import Path
from calibration_state import load,verified
from late_ld4 import ROOT,PREFIX,BRANCH,phase,publish,read,api,upload
head=api(f'git/ref/heads/{BRANCH}')['object']['sha']
matrix=read(f'{PREFIX}/matrix.json',head)
result=copy.deepcopy(load(ROOT/'C'/'result.json'))
result['controls']={}
files={}
for folder in sorted(ROOT.glob('C-blend-*')):
    arm=folder.name
    result['controls'][arm]={}
    for path in sorted(folder.glob('*/summary.json')):
        r=load(path)
        result['controls'][arm][path.parent.name]=r
        dest=f'{PREFIX}/late/{arm}/{path.parent.name}'
        for file in path.parent.glob('*.pt.gz'):
            files[f'{dest}/{file.name}']=file.read_bytes()
        files[f'{dest}/fits.jsonl.gz']=gzip.compress(
            b''.join(p.read_bytes()+b'\n' for p in sorted(path.parent.glob('fit-*.json'))),mtime=0)
for arm,pair in result['controls'].items():
    if len(pair)==2 and all(r['gate']['passed'] and r['accepted']==32 for r in pair.values()):
        result.update(status='Certified',recipe=arm,seeds={
            s:dict(r,checkpoint=r['artifact']) for s,r in pair.items()})
        break
matrix['C']=result
matrix['D']={'status':'Ready' if result['status']=='Certified' else 'Blocked'}
state=dict(phase='C',status=result['status'],recipe=result.get('recipe','ld6-transfer-v1'),
    checkpoint_hashes={s:r['checkpoint']['sha256'] for s,r in result['seeds'].items()},
    phase_work=result['seeds'],hypotheses=['fit changes learned-belief deployment under a strong exact teacher'],
    next_command='python training/archive_ld4_c.py' if result['status']=='Certified' else None)
files[f'{PREFIX}/matrix.json']=json.dumps(matrix,indent=2).encode()
files[f'{PREFIX}/late/state.json']=json.dumps(state,indent=2).encode()
files[f'{PREFIX}/late/diagnose-C.jsonl']=(ROOT/'diagnose-C.jsonl').read_bytes()
for name in ('run_c_repair.py','ld4_tiny_blend.py','archive_ld4_c.py'):
    files[f'training/{name}']=Path(__file__).with_name(name).read_bytes()
import base64
src=api('contents/results/calibration/dice/dashboard.md?ref=7fd50a1')
lines=base64.b64decode(src['content']).decode().splitlines()
ix=next(i for i,v in enumerate(lines) if v.startswith('| Mia |'))
lines.insert(ix+1,'| LD4 | '+' | '.join(matrix[k]['status'] for k in ('G0','G1','A','B','C','D','E'))+' | Pending evaluation |')
lines.extend(['',f'Certified neural phases across ten games: {42+(result["status"]=="Certified")}/50.','', 'See [LD4 phase evidence](matrix.json).'])
files[f'{PREFIX}/dashboard.md']='\n'.join(lines).replace('(ld6/','(../dice/ld6/').replace('(mia/','(../dice/mia/').encode()
p=api(f'git/commits/{head}')['tree']['sha']
tree=api('git/trees',dict(base_tree=p,tree=[dict(path=k,mode='100644',type='blob',sha=upload(b)) for k,b in files.items()]))
new=api('git/commits',dict(message='Archive LD4 Phase C range and fitting controls',tree=tree['sha'],parents=[head]))['sha']
api(f'git/refs/heads/{BRANCH}',dict(sha=new,force=False),method='PATCH')
print(result['status'],new,flush=True)
if result['status']=='Certified':
    teacher=ROOT/'pdcfr+'/'final.npz'
    for stage in 'DE':
        parents={int(s):verified(ROOT,r['checkpoint']) for s,r in result['seeds'].items()}
        result=phase(ROOT,stage,teacher,result,parents,2)
        publish(stage,copy.deepcopy(result),dict(phase=stage,status=result['status'],recipe='ld6-transfer-v1',
                                                hypotheses=[],next_command='python training/archive_ld4_c.py'))
        if result['status']!='Certified':
            break
