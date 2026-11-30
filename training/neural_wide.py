"""BSL-1.0. Neural-only width ablation, exact offline critic, no league training."""
import argparse,json,time
from itertools import count
from math import isfinite
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from neural_only import Game, D, SCALE, chance

class Net(nn.Module):
    def __init__(self,width):
        super().__init__(); self.ft=nn.Linear(D,256);self.h1=nn.Linear(512,width);self.h2=nn.Linear(width,width);self.out=nn.Linear(width,25);self.belief=nn.Linear(width,54)
    def features(self,f):return self.h2(self.h1(self.ft(f).clamp(0,1).flatten(1)).clamp(0,1)).clamp(0,1)
    def forward(self,f,m,mask):
        o=self.out(self.features(f));y=o[:,1:7].reshape(-1,2,3);y=y-(y*m).sum((1,2))[:,None,None]/2
        return o[:,0],y,o[:,7:].reshape(-1,3,6).masked_fill(~mask[:,None,:],-1e9)
    def belief_logits(self,f):return self.belief(self.features(f)).reshape(-1,6,3,3)
def labels(j,p):return (j[:,:,:,None]*p[:,:,None,:]).transpose(0,3,2,1).astype('f')
def belief_ce(l,t):return -(t*l.masked_fill(~(t>0),-1e9).log_softmax(-1)).sum((1,2,3)).mean()
@torch.no_grad()
def belief_metrics(model,f,t,w):
    lp=model.belief_logits(f).masked_fill(~(t>0),-1e9).log_softmax(-1);post=t/t.sum(-1,keepdim=True).clamp_min(1e-30);ce=-(t*lp).sum((1,2,3)).numpy();ent=-(t*post.clamp_min(1e-30).log()).sum((1,2,3)).numpy();w=w/w.sum();return dict(belief_kl=float(w@(ce-ent)),uniform_history_belief_kl=float((ce-ent).mean()))
def save_atomic(path, write):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        write(stream)
    temporary.replace(path)


def save_results(path, records):
    save_atomic(path, lambda stream: stream.write(json.dumps(records, indent=2).encode()))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--width',type=int,default=64);ap.add_argument('--weight',type=float,default=.1);ap.add_argument('--epochs',type=int);ap.add_argument('--seed',type=int,default=42);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--resume',action='store_true');ap.add_argument('--nash',type=Path);ap.add_argument('--ivey-target',type=float);ap.add_argument('--eta',type=float,default=.25);ap.add_argument('--tau-half-life',type=float);ap.add_argument('--tau-anneal-start',type=int,default=0);ap.add_argument('--nash-target',type=float);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
    if a.nash_target is not None and (not isfinite(a.nash_target) or a.nash_target < 0):
        ap.error('Nash target must be finite and nonnegative')
    if a.epochs is None and a.nash_target is None:
        a.epochs = 20
    game=Game(16);ix=game.ids;model=Net(a.width);magnet_model=Net(a.width);magnet_model.load_state_dict(model.state_dict());buffer=[];league=[];records=[];start=0;config=dict(width=a.width,weight=a.weight,hands=100000,seed=a.seed,updates=120,coverage=.5,eta=a.eta,tau=.1,lr=.0005,parameters=sum(p.numel() for p in model.parameters()));print(config,flush=True)
    if a.tau_half_life is not None:
        if a.tau_half_life <= 0 or a.tau_anneal_start < 0:
            ap.error('invalid tau schedule')
        config.update(tau_half_life=a.tau_half_life, tau_anneal_start=a.tau_anneal_start)
    path=a.nash or Path(__file__).resolve().parents[1]/'experiments/negamix_joint_control/nash_16.npz'
    if not path.exists():
        from capped import solve
        import os
        cwd=Path.cwd()
        os.chdir(a.output.resolve())
        try:
            path=Path.cwd()/'nash_16.npz'
            if not path.exists() and not solve(16,limit=60)['success']:
                raise RuntimeError('Nash reference LP did not solve')
        finally:
            os.chdir(cwd)
    with np.load(path) as z:nash=(z['x'],z['y'])
    assert abs(game.br(game.matrix@nash[1],0)[0]+game.br(-game.matrix.T@nash[0],1)[0])<1e-7
    if a.resume:
        s=torch.load(a.output/'resume.pt',weights_only=False);assert s['config']==config;start=s['epoch'];model.load_state_dict(s['model']);magnet_model.load_state_dict(s['magnet']);rng.bit_generator.state=s['rng'];buffer=s['buffer'];records=json.loads((a.output/'results.json').read_text())[:start] if start else []
        for e in range(start):
            with np.load(a.output/f'league_{e}.npz') as z:league.extend([(z['x'],z['y']),(z['ivey0'],z['ivey1'])])
    if not a.resume and any((a.output / name).exists() for name in ('results.json', 'resume.pt')):
        raise FileExistsError('Use --resume or a fresh output directory')
    (a.output/'config.json').write_text(json.dumps(config,indent=2))
    def checkpoint(epoch):
        state = dict(epoch=epoch, buffer=buffer, rng=rng.bit_generator.state,
                     magnet=magnet_model.state_dict(), model=model.state_dict(), config=config)
        save_atomic(a.output / 'resume.pt', lambda stream: torch.save(state, stream))

    if not a.resume:
        checkpoint(0)
    epochs = count(start) if a.epochs is None else range(start, a.epochs + 1)
    for e in epochs:
        now=time.perf_counter();p,r,f,m,mask,j=game.policy(model);metrics,xy,iv=game.metrics(p,nash,league);ff=torch.from_numpy(f[ix]);tgt=torch.from_numpy(labels(j[ix],p[ix]));reach=np.zeros(game.N);reach[0]=1
        for h in range(game.N):
            if not game.ch[h]:continue
            J=chance(game.pub[h])*np.outer(*r[h]);Z=J.sum();i=game.owner[h]
            if i>=0:w=(J.sum(1) if i==0 else J.sum(0))/Z@p[h,:,:len(game.ch[h])]
            else:w=np.array([(chance(game.pub[c])*np.outer(*r[h])).sum()/Z for c in game.ch[h]])
            reach[game.ch[h]]=reach[h]*w
        row=dict(epoch=e,ivey=metrics['ivey'],nash_loss=metrics['nash_loss'],league=metrics['league'],worst_archived_ivey_loss=max([0.]+[-x for x in metrics['league'][1::2]]),**belief_metrics(model,ff,tgt,reach[ix]),eval_seconds=time.perf_counter()-now)
        records.append(row)
        league.extend([xy, iv])
        model_path = a.output / f'epoch_{e}.pt'
        league_path = a.output / f'league_{e}.npz'
        if not model_path.exists():
            save_atomic(model_path, lambda stream: torch.save(model.state_dict(), stream))
        if not league_path.exists():
            save_atomic(league_path, lambda stream: np.savez_compressed(
                stream, x=xy[0], y=xy[1], ivey0=iv[0], ivey1=iv[1]))
        save_results(a.output / 'results.json', records)
        print(e, round(row['ivey'], 3), round(row['nash_loss'], 3),
              round(row['belief_kl'], 5), round(row['eval_seconds'], 3), flush=True)
        if (e == a.epochs
                or (a.ivey_target is not None and row['ivey'] < a.ivey_target)
                or (a.nash_target is not None and row['nash_loss'] <= a.nash_target)):
            break
        if e%5==0:magnet_model.load_state_dict(model.state_dict())
        with torch.no_grad():_,_,lg=magnet_model(ff,torch.from_numpy(m[ix].astype('f')),torch.from_numpy(mask[ix]));magnet=p.copy();magnet[ix]=lg.softmax(-1).numpy()
        tau = config['tau']
        if a.tau_half_life is not None:
            tau *= 2 ** (-max(0, e - a.tau_anneal_start) / a.tau_half_life)
        counts=game.sample_counts(r,p,100000,rng);v,t=game.targets(p,r,m,mask,a.eta,tau,magnet);buffer.append(([torch.from_numpy(x[ix].astype('f')) for x in (f,m,v,t)]+[torch.from_numpy(mask[ix]),tgt],counts[ix].astype(float)));buffer=buffer[-5:];data=[torch.cat([b[0][k] for b in buffer]) for k in range(6)];w=np.concatenate([b[1] for b in buffer]);w/=w.sum();w=.5*w+.5/len(w);opt=torch.optim.AdamW(model.parameters(),lr=.0005);now=time.perf_counter()
        for _ in range(120):
            ids=rng.choice(len(w),1024,p=w);ff,mm,yy,pp,ma,bt=[x[ids] for x in data];vv,cf,logits=model(ff,mm,ma);base=F.mse_loss(vv,(yy[:,0]*mm[:,0]).sum(1)/SCALE)+2*F.mse_loss(cf,yy/SCALE)-.12*(pp*logits.log_softmax(-1)).sum(-1).mean();bc=belief_ce(model.belief_logits(ff),bt);loss=base+a.weight*bc;opt.zero_grad();loss.backward();opt.step()
        row.update(hands=100000,tau=tau,train_seconds=time.perf_counter()-now,loss=float(loss.detach()),base_loss=float(base.detach()),belief_loss=float(bc.detach()));save_results(a.output / 'results.json', records)
        checkpoint(e + 1)
if __name__=='__main__':main()
