"""Reference neural-only Leduc training. No lookahead or regret update at decision time.
Offline, enumerate the frozen policy and evaluate it exactly for a low-variance critic.
Sample public trajectories in aggregate; no Nash or league data enter training.
This is a new reference implementation, not the historical native pilot or full R-NaD.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from capped import children, build, solve

R=3; A=6; D=83; SCALE=8.
X,Y=np.indices((R,R)); PRIOR=2*(2-(X==Y))/30

def chance(pub):
    return PRIOR if pub<0 else PRIOR*(2-(X==pub).astype(int)-(Y==pub).astype(int))/4

def encode(s,r,m):
    street,actor,c0,c1,raise_,bets,checks,pub=s; c=[c0,c1]; z=np.zeros((2,D),np.float32)
    for k in range(2):
        h=actor^k; off=0
        for val,width in [(street,2),(k,2),(h,2),(c[h],17),(c[h^1],17),(raise_,17),(bets,5),(checks,2),(pub+1,4)]:
            z[k,off+val]=1;off+=width
        z[k,off:off+6]=r[[k,k^1]].ravel();off+=6
        z[k,off:off+6]=m[[k,k^1]].ravel();off+=6
        z[k,off:off+3]=[(c0+c1)/32,(c[h^1]-c[h])/16,(16-c[h])/16];off+=3
        assert off==D
    return z

class Net(nn.Module):
    def __init__(self):
        super().__init__(); self.ft=nn.Linear(D,256); self.h1=nn.Linear(512,32);self.h2=nn.Linear(32,32);self.out=nn.Linear(32,25)
    def forward(self,f,m,mask):
        z=self.ft(f).clamp(0,1).flatten(1);z=self.h1(z).clamp(0,1);z=self.h2(z).clamp(0,1);o=self.out(z)
        y=o[:,1:7].reshape(-1,2,3);y=y-(y*m).sum((1,2))[:,None,None]/2
        return o[:,0],y,o[:,7:].reshape(-1,3,6).masked_fill(~mask[:,None,:],-1e9)

@torch.no_grad()
def instant_policy(model, state, ranges, legal_count):
    """One public-state forward pass. Select the actual rank's row to play.
    ranges are reach factors in absolute player order; neither actual private
    card is an input. Beliefs after the observed action follow from Bayes.
    """
    i=state[1];J=chance(state[-1])*np.outer(*ranges);J/=J.sum();m=np.stack([J.sum(1),J.sum(0)])[[i,1-i]]
    f=encode(state,ranges[[i,1-i]],m);mask=np.arange(A)<legal_count
    v,cf,l=model(torch.from_numpy(f[None]),torch.from_numpy(m[None].astype('f')),torch.from_numpy(mask[None]))
    p=l.softmax(-1).numpy()[0];p=(1-1e-5)*p+1e-5*mask[None,:]/legal_count;p/=p.sum(1,keepdims=True)
    return p, float(v[0])*SCALE,cf.numpy()[0]*SCALE

def beliefs_after(joint,p):
    """Actor-relative joint, p[private type, action]. Exact Bayes; zero-mass actions undefined."""
    aj=joint[:,:,None]*p[:,None,:];pa=aj.sum((0,1));b=np.concatenate([aj.sum(1),aj.sum(0)],axis=0).T
    return np.divide(b,pa[:,None],out=np.zeros_like(b),where=pa[:,None]>0),pa

class Game:
    def __init__(self,stack):
        if stack not in (8,16): raise ValueError('reference feature encoder supports 4 or 8 BB')
        self.stack=stack;self.s=[];self.ch=[];self.depth=[];self.owner=[];self.pub=[];self.term=[];self.groups=[[],[]];self.seq=[R,R]
        def walk(s,ps,depth):
            j=len(self.s);self.s.append(s);self.ch.append([]);self.depth.append(depth);self.term.append(np.zeros((R,R)))
            if s[0] in ('show','fold'):
                c,pub=s[1:3];self.owner.append(-1);self.pub.append(pub)
                v=(-1 if s[3]==0 else 1)*min(c) if s[0]=='fold' else c[0]*np.sign((X==pub)*R+X-((Y==pub)*R+Y))
                self.term[j]=chance(pub)*v;return j
            i=-2 if s[0]=='end' else s[1];self.owner.append(i);self.pub.append(s[-1]);starts=[]
            for t in children(s,stack,R,4):
                p=list(ps)
                if i>=0:p[i]=self.seq[i];starts.append(p[i]);self.seq[i]+=R
                self.ch[j].append(walk(t,p,depth+1))
            if i>=0:self.groups[i].append((ps[i],starts,j))
            return j
        walk((0,0,1,1,2,0,0,-1),[0,0],0);self.N=len(self.s);self.term=np.array(self.term);self.ids=np.flatnonzero(np.array(self.owner)>=0);self.layers=[np.flatnonzero(np.array(self.depth)==d) for d in range(max(self.depth)+1)]
        self.matrix,self.E,self.b,g=build(stack);assert tuple(self.seq)==self.matrix.shape;assert all([(p,ks) for p,ks,j in self.groups[i]]==g[i] for i in range(2))
    @torch.no_grad()
    def policy(self, model, forward_histories=None, condition_on_joint=False, uniform_mix=1e-5):
        r=np.zeros((self.N,2,R));r[0]=1/R;p=np.zeros((self.N,R,A));feat=np.zeros((self.N,2,D),np.float32);mass=np.zeros((self.N,2,R));mask=np.zeros((self.N,A),bool);joint=np.zeros((self.N,R,R));
        for layer in self.layers:
            ids=[j for j in layer if self.owner[j]>=0]
            for j in ids:
                i=self.owner[j];rr=r[j];J=chance(self.pub[j])*np.outer(*rr);J/=J.sum();m=np.stack([J.sum(1),J.sum(0)]);mass[j]=m[[i,1-i]];joint[j]=J if i==0 else J.T;feat[j]=encode(self.s[j],rr[[i,1-i]],mass[j]);mask[j,:len(self.ch[j])]=True
            if ids:
                inputs = (torch.from_numpy(feat[ids]), torch.from_numpy(mass[ids].astype('f')),
                          torch.from_numpy(mask[ids]))
                if condition_on_joint:
                    outputs = forward_histories(ids, *inputs, torch.from_numpy(joint[ids].astype('f')))
                else:
                    outputs = model(*inputs) if forward_histories is None else forward_histories(ids, *inputs)
                _, _, logits = outputs
                p[ids] = logits.softmax(-1).numpy()
                p[ids] = (1-uniform_mix)*p[ids]+uniform_mix*mask[ids,None,:]/mask[ids].sum(1)[:,None,None]
                p[ids]/=p[ids].sum(2,keepdims=True)
            for j in layer:
                i=self.owner[j]
                for a,c in enumerate(self.ch[j]):
                    r[c]=r[j]
                    if i>=0:r[c,i]*=p[j,:,a];r[c,i]/=r[c,i].sum()
        return p,r,feat,mass,mask,joint
    def realization(self,p):
        out=[]
        for i in (0,1):
            x=np.ones(self.seq[i]);
            for parent,ks,j in reversed(self.groups[i]):x[np.array(ks)[:,None]+np.arange(R)]=p[j,:,:len(ks)].T*x[parent:parent+R]
            assert np.max(abs(self.E[i]@x-self.b[i]))<1e-8;out.append(x)
        return out
    def br(self,v,i):
        v=v.copy();x=np.zeros(self.seq[i]);x[:R]=1;sel=[]
        for parent,ks,j in self.groups[i]:
            ix=np.array(ks)[:,None]+np.arange(R);z=v[ix];a=ix[z.argmax(0),np.arange(R)];v[parent:parent+R]+=z.max(0);sel.append((parent,a))
        for parent,a in reversed(sel):x[a]=x[parent:parent+R]
        assert np.max(abs(self.E[i]@x-self.b[i]))<1e-8
        return v[:R].sum(),x
    def metrics(self,p,nash,league):
        x,y=self.realization(p);A=self.matrix;u,b0=self.br(A@y,0);v,b1=self.br(-A.T@x,1)
        assert abs(b0@(A@y)-u)<1e-8 and abs(x@(A@b1)+v)<1e-8
        score=lambda z:float((x@(A@z[1])-z[0]@(A@y))*250)
        return dict(ivey=float((u+v)*250),nash_loss=-score(nash),league=[score(z) for z in league]),(x,y),(b0,b1)
    def sample_counts(self,r,p,hands,rng):
        counts=np.zeros(self.N,np.int64);counts[0]=hands
        for j in range(self.N):
            if not self.ch[j] or not counts[j]:continue
            i=self.owner[j];rr=r[j];J=chance(self.pub[j])*np.outer(*rr);Z=J.sum()
            if i>=0:
                m=(J.sum(1) if i==0 else J.sum(0))/Z;w=m@p[j,:,:len(self.ch[j])]
            else:w=np.array([(chance(self.pub[c])*np.outer(*rr)).sum()/Z for c in self.ch[j]])
            assert abs(w.sum()-1)<1e-8,(j,w);counts[self.ch[j]]=rng.multinomial(counts[j],w/w.sum())
        assert counts[np.array(self.owner)==-1].sum()==hands
        return counts
    def targets(self,p,r,mass,mask,eta,tau,magnet):
        M=self.term.copy();v=np.zeros((self.N,2,R));target=p.copy()
        for j in range(self.N-1,-1,-1):
            i=self.owner[j];ch=self.ch[j]
            if i==-1:continue
            if i==-2:M[j]=M[ch].sum(0);continue
            n=len(ch);pol=p[j,:,:n].T;rr=r[j];W=chance(self.pub[j]);den=W@rr[1] if i==0 else W.T@rr[0];q=np.stack([(M[c]@rr[1] if i==0 else -M[c].T@rr[0])/np.maximum(den,1e-30)/2 for c in ch],1)
            # Magnetic mirror descent target; critic is exact for frozen profile, not Nash.
            z=(np.log(np.maximum(p[j,:,:n],1e-30))+eta*(q+tau*np.log(np.maximum(magnet[j,:,:n],1e-30))))/(1+eta*tau);z-=z.max(1,keepdims=True);z=np.exp(z);target[j,:,:n]=z/z.sum(1,keepdims=True)
            M[j]=(M[ch]*(pol[:,:,None] if i==0 else pol[:,None,:])).sum(0)
            J=W*np.outer(*rr);Z=J.sum();v[j]=np.stack([M[j]@rr[1]*rr[0],-M[j].T@rr[0]*rr[1]])[[i,1-i]]/(2*Z*np.maximum(mass[j],1e-30))
        assert np.max(abs((v[self.ids]*mass[self.ids]).sum((1,2))))<1e-7
        return v,target

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stack',type=int,default=16);ap.add_argument('--hands',type=int,default=100000);ap.add_argument('--epochs',type=int,default=10);ap.add_argument('--updates',type=int,default=120);ap.add_argument('--seed',type=int,default=42);ap.add_argument('--output',type=Path,default=Path('runs/neural_only'));ap.add_argument('--eta',type=float,default=.25);ap.add_argument('--tau',type=float,default=.1);ap.add_argument('--nash',type=Path);args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True);torch.manual_seed(args.seed);torch.set_num_threads(2);rng=np.random.default_rng(args.seed);game=Game(args.stack);model=Net();buffer=[];league=[];records=[];magnet_model=Net();magnet_model.load_state_dict(model.state_dict());
    path=args.nash or Path(__file__).resolve().parents[1]/'experiments/negamix_joint_control'/f'nash_{args.stack}.npz'
    if not path.exists():
        import os
        cwd=os.getcwd();os.chdir(args.output.resolve())
        try:assert solve(args.stack,limit=60)['success'];path=Path.cwd()/f'nash_{args.stack}.npz'
        finally:os.chdir(cwd)
    with np.load(path) as z:nash=(z['x'],z['y'])
    assert abs(game.br(game.matrix@nash[1],0)[0]+game.br(-game.matrix.T@nash[0],1)[0])<1e-7
    for e in range(args.epochs+1):
        start=time.perf_counter();p,r,f,m,mask,joint=game.policy(model);metrics,xy,iv=game.metrics(p,nash,league);row=dict(epoch=e,**metrics,policy_enumeration_seconds=time.perf_counter()-start);records.append(row);print(json.dumps(row),flush=True);torch.save(model.state_dict(),args.output/f'epoch_{e}.pt');np.savez_compressed(args.output/f'league_{e}.npz',x=xy[0],y=xy[1],ivey0=iv[0],ivey1=iv[1]);league.extend([xy,iv]);(args.output/'results.json').write_text(json.dumps(records,indent=2))
        if e==args.epochs:break
        if e%5==0:magnet_model.load_state_dict(model.state_dict())
        # Evaluate magnetic policy at current trunk beliefs, not its own historical beliefs.
        ix=game.ids
        with torch.no_grad():_,_,lg=magnet_model(torch.from_numpy(f[ix]),torch.from_numpy(m[ix].astype('f')),torch.from_numpy(mask[ix]));magnet=p.copy();magnet[ix]=lg.softmax(-1).numpy()
        t=time.perf_counter();counts=game.sample_counts(r,p,args.hands,rng);row['sample_seconds']=time.perf_counter()-t;v,tgt=game.targets(p,r,m,mask,args.eta,args.tau,magnet);buffer.append(([torch.from_numpy(a[ix].astype('f')) for a in (f,m,v,tgt)]+[torch.from_numpy(mask[ix])],counts[ix].astype(float)));buffer=buffer[-5:];data=[torch.cat([b[0][k] for b in buffer]) for k in range(5)];w=np.concatenate([b[1] for b in buffer]);w/=w.sum();opt=torch.optim.AdamW(model.parameters(),lr=.0005);t=time.perf_counter()
        for _ in range(args.updates):
            ids=rng.choice(len(w),1024,p=w);ff,mm,yy,pp,ma=[a[ids] for a in data];vv,cf,logits=model(ff,mm,ma);loss=F.mse_loss(vv,(yy[:,0]*mm[:,0]).sum(1)/SCALE)+2*F.mse_loss(cf,yy/SCALE)-.12*(pp*logits.log_softmax(-1)).sum(-1).mean();opt.zero_grad();loss.backward();opt.step()
        row.update(hands=args.hands,decisions=int(counts[ix].sum()),train_seconds=time.perf_counter()-t,loss=float(loss.detach()));(args.output/'results.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':main()
