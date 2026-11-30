import functools, time, json, sys
import numpy as np
from scipy.sparse import coo_matrix, hstack
from scipy.optimize import linprog
# integer half-BB chips, ante=1, opening minimum=2, total stack includes ante.
# public betting state: street, actor, total contributions, last full raise, bets, checks, public rank (-1 initially).
def successors(s, stack, ranks, cap=4):
    street,i,a,b,m,n,checks,pub=s
    c=[a,b];o=1-i;owed=c[o]-c[i]
    def end(c):
        if street==1: return [('show',tuple(c),pub)]
        if c[0]==stack: return [('show',tuple(c),p) for p in range(ranks)] # chance handled by caller
        return [(1,0,*c,2,0,0,p) for p in range(ranks)]
    out=[]
    if owed:
        out.append(('fold',tuple(c),pub,i))
        cc=c.copy();cc[i]+=owed;out.append(('end',tuple(cc),street,pub))
    elif checks:
        out.append(('end',tuple(c),street,pub))
    else:
        out.append((street,o,*c,m,n,1,pub))
    if n<cap:
        rem=stack-c[o];k=2; inc=set()
        while k<=rem:
            if k>=m:inc.add(k)
            k*=2
        if rem>0:inc.add(rem)
        for d in sorted(inc):
            cc=c.copy();cc[i]=c[o]+d;out.append((street,o,*cc,d,n+1,0,pub))
    return out

def children(s,stack,ranks,cap):
    if s[0]=='end':
        _,c,street,pub=s
        if street==1:return [('show',c,pub)] # deterministic transition
        if c[0]==stack:return [('show',c,p) for p in range(ranks)]
        return [(1,0,*c,2,0,0,p) for p in range(ranks)]
    return successors(s,stack,ranks,cap)

def count(stack,ranks,cap):
    @functools.lru_cache(None)
    def rec(s):
        if s[0] in ('show','fold'):return (1,0,0,0,0,1)
        ch=children(s,stack,ranks,cap);v=np.sum([rec(c) for c in ch],axis=0).tolist();v[0]+=1
        if s[0]=='end':v[4]+=1
        else:v[1+s[1]]+=1;v[3]+=len(ch)
        return tuple(v)
    return rec((0,0,1,1,2,0,0,-1))

if __name__=='__main__':
 for stack in (8,16,32,64):
    print(stack, count(stack,3,4),flush=True)

def build(stack,ranks=3,cap=4):
    m=ranks; seq=[m,m]; groups=[[],[]]; ar=[];ac=[];av=[]
    X,Y=np.indices((m,m)); prior=2*(2-(X==Y))/(2*m*(2*m-1))
    def walk(s,ps):
        if s[0] in ('show','fold'):
            c,pub=s[1:3];W=prior if pub<0 else prior*(2-(X==pub).astype(int)-(Y==pub).astype(int))/(2*m-2)
            if s[0]=='fold': val=(-1 if s[3]==0 else 1)*min(c)
            else:
                assert c[0]==c[1]; val=c[0]*np.sign((X==pub)*m+X-((Y==pub)*m+Y))
            mat=W*val
            for x,y in zip(*np.nonzero(mat)):
                ar.append(ps[0]+x);ac.append(ps[1]+y);av.append(mat[x,y])
            return
        ch=children(s,stack,ranks,cap)
        if s[0]=='end':
            for t in ch:walk(t,ps)
            return
        i=s[1]; starts=[]
        for t in ch:
            k=seq[i];seq[i]+=m;starts.append(k)
            p=list(ps);p[i]=k;walk(t,p)
        groups[i].append((ps[i],starts))
    walk((0,0,1,1,2,0,0,-1),[0,0])
    Es=[];bs=[]
    for i in range(2):
        row=list(range(m));col=list(range(m));data=[1.]*m
        for j,(parent,starts) in enumerate(groups[i],1):
            for x in range(m):
                row.append(j*m+x);col.append(parent+x);data.append(-1.)
                for k in starts:row.append(j*m+x);col.append(k+x);data.append(1.)
        E=coo_matrix((data,(row,col)),shape=(m*(1+len(groups[i])),seq[i])).tocsr();b=np.zeros(E.shape[0]);b[:m]=1
        Es.append(E);bs.append(b)
    A=coo_matrix((av,(ar,ac)),shape=tuple(seq)).tocsr();A.eliminate_zeros()
    return A,Es,bs,groups

def solve(stack,ranks=3,cap=4,limit=8):
    start=time.perf_counter();A,(E,F),(b,d),groups=build(stack,ranks,cap);n=A.shape[0];q=len(d)
    out=dict(stack_half_bb=stack,ranks=ranks,cap=cap,seq=A.shape,eq=[len(b),len(d)],nnz=A.nnz,build_seconds=time.perf_counter()-start)
    print('built',out,flush=True)
    from scipy.sparse import csr_matrix
    eq=hstack([E,csr_matrix((E.shape[0],q))],format='csr');ub=hstack([-A.T,F.T],format='csr')
    start=time.perf_counter();sol=linprog(np.r_[np.zeros(n),-d],A_ub=ub,b_ub=np.zeros(A.shape[1]),A_eq=eq,b_eq=b,bounds=[(0,None)]*n+[(None,None)]*q,method='highs-ipm',options={'time_limit':limit,'dual_feasibility_tolerance':1e-8,'primal_feasibility_tolerance':1e-8,'ipm_optimality_tolerance':1e-9});out.update(seconds=time.perf_counter()-start,status=sol.message,success=sol.success)
    if sol.success:
        x=sol.x[:n];y=-sol.ineqlin.marginals
        def br(v,g):
            v=v.copy()
            for parent,ks in g:
                for j in range(ranks):v[parent+j]+=max(v[k+j] for k in ks)
            return float(v[:ranks].sum())
        U=br(A@y,groups[0]);L=-br(-A.T@x,groups[1]);out.update(value_chips=-sol.fun,lower=L,upper=U,nashconv_chips=U-L,flow_error=max(np.max(abs(E@x-b)),np.max(abs(F@y-d))),min_realization=min(x.min(),y.min()))
        np.savez_compressed(f'nash_{stack}.npz',x=x,y=y)
    print(out,flush=True);return out

if __name__=='__main__' and len(sys.argv)>1:
    results=[]
    for stack in map(int,sys.argv[1:]):
        results.append(solve(stack))
        with open('results.json','w') as f:json.dump(results,f,indent=2)
