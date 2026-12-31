import sys, os; sys.path.insert(0,"../../lib"); import ofbench as B, numpy as np
def ofu(N):
    c=B.Case("of/grid%d"%N); t=c.times()[-1][1]; return np.moveaxis(c.field(t,"U")[:,:2].reshape(N,N,2),-1,0)
def co(u,n=20):
    k=u.shape[-1]//n; return u.reshape(2,n,k,n,k).mean((2,4))
O={N:ofu(N) for N in (20,40,80,160)}; P={(N,c):np.load("pict/grid%d_c%d.npz"%(N,c))["u"] for N in (20,40,80) for c in (2,8,102) if os.path.exists("pict/grid%d_c%d.npz"%(N,c))}
ref=(4*co(O[160])-co(O[80]))/3 # Richardson, 2nd order
m=np.ones((20,20),bool); m[-2:,:2]=m[-2:,-2:]=False
def e(u): d=np.sqrt(((co(u)-ref)**2).sum(0)); return "l2 %.2e  linf %.2e | without lid corners l2 %.2e linf %.2e"%(np.sqrt((d**2).mean()),d.max(),np.sqrt((d[m]**2).mean()),d[m].max())
for N in (20,40,80,160): print("OpenFOAM N=%3d      "%N,e(O[N]))
for k in sorted(P): print("PICT     N=%3d corr %d"%k,e(P[k]))
for k in sorted(P):
    d=np.sqrt(((P[k]-O[k[0]])**2).sum(0)); print("PICT - OpenFOAM same mesh N=%d corr %d: l2 %.2e linf %.2e"%(*k,np.sqrt((d**2).mean()),d.max()))
