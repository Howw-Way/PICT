import sys; sys.path.insert(0,"../../lib"); import torch, ofbench as B, numpy as np
c=B.Case("of/tutorial/cavity"); idx=B.block_cells([(20,20)])[0]; g=B.grid_from_cells(c,idx); of=np.moveaxis(c.field(0.5,"U")[idx][...,:2],-1,0); lid=torch.tensor([[1.,0.]],dtype=torch.float64,device="cuda")
res={}
def run(dt,corr,fd="FD",nonortho=False):
    dom=B.pict_domain([g],0.01); b=dom.getBlock(0); b.CloseAllBoundaries(); b.CloseBoundary("+y",lid); dom.PrepareSolve()
    s=B.pict_sim(dom,dt,non_orthogonal=nonortho,pressure_tol=1e-11,correctors=corr,corrector=fd); B.advance(s,int(round(0.3/dt))); return B.to_np(b.velocity)[0]
for dt,corr,fd in ((0.005,2,"FD"),(0.005,4,"FD"),(0.005,8,"FD"),(0.005,16,"FD"),(0.0025,2,"FD"),(0.001,2,"FD"),(0.0005,2,"FD"),(0.005,2,"FVM_CENTER"),(0.0005,2,"FVM_CENTER"),(0.005,16,"FVM_CENTER")):
    v=run(dt,corr,fd); d=v-of; j,i=np.unravel_index(np.abs(d).max(0).argmax(),(20,20)); res[(dt,corr,fd)]=v
    print("dt %.4f corr %2d %-10s  l2 %.2e  linf %.2e at (j=%d,i=%d)"%(dt,corr,fd,np.sqrt((d**2).sum(0).mean()),np.abs(d).max(),j,i),flush=True)
