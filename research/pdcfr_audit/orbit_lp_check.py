# SPDX-License-Identifier: BSL-1.0
import numpy as np, orbit_lp as O, scipy.sparse as sp
from scipy.optimize import linprog
# monkeypatch: solve with rectangular rows removed -> exposure should be >0
P=6; S=np.array([1,1,1,1,1,.1])
res,L,X,Y,ia,ib=O.solve(P,3,S,S)
print('coupled: status',res.status,'exposure',-res.fun)
src=open('orbit_lp.py').read().replace("            eq.append(d); beq.append(0.)\n    def tomat","            pass\n    def tomat")
ns={}; exec(compile(src.replace("if __name__=='__main__':","if False:"),'x','exec'),ns)
res2,*_=ns['solve'](P,3,S,S)
print('uncoupled: status',res2.status,'exposure',-res2.fun)
