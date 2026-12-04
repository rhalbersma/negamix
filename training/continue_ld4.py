# SPDX-License-Identifier: BSL-1.0
"""Run the selected LD4 checkpoint pair through the LD6 continuation recipes."""
import json, os, sys
from pathlib import Path
from calibration_state import component, identifier, load, verified, write
from calibrate_ld4 import phase
import base64, hashlib, subprocess

def api(path,payload=None,method=None):
    cmd=['gh','api',f'repos/rhalbersma/negamix/{path}']
    if method:
        cmd+=['--method',method]
    if payload is not None:
        cmd+=['--input','-']
    return json.loads(subprocess.check_output(cmd,input=json.dumps(payload).encode() if payload is not None else None))

def upload(data):
    sha=hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
    result=api('git/blobs',dict(content=base64.b64encode(data).decode(),encoding='base64'))
    assert result['sha']==sha
    return sha

ROOT=Path(os.environ['LD_LATE'])
PREFIX='results/calibration/ld4'
BRANCH='research/ld4-calibration'
BASE='bb2c1fa5b869d521e188b0a82b2aa76c61950bb2'

def read(path, rev):
    import base64
    return json.loads(base64.b64decode(api(f'contents/{path}?ref={rev}')['content']))

def publish(stage,record,state):
    import gzip,copy,base64
    record=copy.deepcopy(record)
    head=api(f'git/ref/heads/{BRANCH}')['object']['sha']
    matrix=read(f'{PREFIX}/matrix.json',head)
    files={}
    for seed in ('0','42'):
        folder=ROOT/stage/seed
        rows=[load(p) for p in sorted(folder.glob('fit-*.json'))]
        endpoint=rows[-1]
        record['seeds'][seed]['fit_seconds_lifetime']=endpoint['fit_seconds']
        record['seeds'][seed]['elapsed_s_lifetime']=endpoint['seconds']
        for path in folder.glob('*.pt.gz'):
            files[f'{PREFIX}/late/{stage}/{seed}/{path.name}']=path.read_bytes()
        files[f'{PREFIX}/late/{stage}/{seed}/fits.jsonl.gz']=gzip.compress(
            b''.join(json.dumps(r,separators=(',',':')).encode()+b'\n' for r in rows),mtime=0)
    matrix[stage]=record
    k='BCDE'.index(stage)
    if record['status']=='Certified' and k<3:
        matrix['BCDE'[k+1]]={'status':'Ready','parent':stage}
    for path in ROOT.glob('diagnose-*.jsonl'):
        files[f'{PREFIX}/late/{path.name}']=path.read_bytes()
    state['last_phase']=stage
    state['checkpoint_hashes']={s:v['checkpoint']['sha256'] for s,v in record['seeds'].items()}
    state['phase_work']=record['seeds']
    files[f'{PREFIX}/matrix.json']=(json.dumps(matrix,indent=2)+'\n').encode()
    files[f'{PREFIX}/late/state.json']=(json.dumps(state,indent=2)+'\n').encode()
    files['training/continue_ld4.py']=Path(__file__).read_bytes()
    if (ROOT.parent/'transition_ld4.py').exists():
        files['training/audit_ld4_transition.py']=(ROOT.parent/'transition_ld4.py').read_bytes()
    inherited=api('contents/results/calibration/dice/dashboard.md?ref=7fd50a1')
    report=base64.b64decode(inherited['content']).decode().splitlines()
    ix=next(i for i,line in enumerate(report) if line.startswith('| Mia |'))
    labels=[matrix[p]['status'] for p in ('G0','G1','A','B','C','D','E')]
    report.insert(ix+1,'| LD4 | '+' | '.join(labels)+' | Pending evaluation |')
    report.extend(['','LD4 phase evidence is recorded in [the LD4 matrix](matrix.json).'])
    files[f'{PREFIX}/dashboard.md']=('\n'.join(report)+'\n').encode()
    parent=api(f'git/commits/{head}')['tree']['sha']
    tree=api('git/trees',dict(base_tree=parent,tree=[dict(path=p,mode='100644',type='blob',sha=upload(b)) for p,b in files.items()]))
    new=api('git/commits',dict(message=f'Archive LD4 Phase {stage} boundary and paired evidence',tree=tree['sha'],parents=[head]))['sha']
    api(f'git/refs/heads/{BRANCH}',dict(sha=new,force=False),method='PATCH')
    print(stage,new,flush=True)

def main():
    teacher=ROOT/'pdcfr+'/'final.npz'
    assert component(teacher,ROOT)['sha256']=='1336a3058e235ae3d8574461a563c745f001fa109f5f2041c638349af6d70cbc'
    prior=read(f'{PREFIX}/matrix.json',BASE)['A']
    assert prior['status']=='Certified'
    for s,r in prior['seeds'].items():
        p=f'A/{s}/resume.pt.gz'
        assert component(ROOT/p,ROOT)['sha256']==r['sha256']
        r['checkpoint']={'path':p,'sha256':r['sha256']}
        r['playing_adam_steps']=45696 if s=='0' else 38400
        r['proposal_adam_steps']=0
        r['teacher_rounds']=265
    parents={int(s):verified(ROOT,r['checkpoint']) for s,r in prior['seeds'].items()}
    for stage in 'BCDE':
        file=ROOT/stage/'result.json'
        record=load(file) if file.exists() else phase(ROOT,stage,teacher,prior,parents,2)
        assert record['identity']['prior']==identifier(prior)
        passed=record['status']=='Certified'
        if not passed:
            import subprocess
            diag=Path(os.environ['LD_DIAGNOSE'])
            with (ROOT/f'diagnose-{stage}.jsonl').open('w') as stream:
                subprocess.run([sys.executable,str(diag),str(ROOT),stage],stdout=stream,check=True)
        state=dict(recipe='ld6-transfer-v1',status=record['status'],phase=stage,
                   next_command=('python training/continue_ld4.py' if passed else 'Review phase diagnosis and run bounded repair controls'),
                   hypotheses=[] if passed else ['teacher convergence','moving-target projection','observation-1 range transfer'])
        published=ROOT/stage/'published'
        if not published.exists():
            publish(stage,record,state)
            published.touch()
        if not passed:
            break
        prior=record
        parents={int(s):verified(ROOT,r['checkpoint']) for s,r in record['seeds'].items()}

if __name__=='__main__':
    main()
