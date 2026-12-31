"""Grid refinement at Re=10, steady state (t=0.5): both solvers on N x N with dt/h^2 fixed... compared on the coarse 20x20 cells with a fine-grid (Richardson-free, N=320 OpenFOAM) solution. usage: study_grid.py of|pict"""
import sys, os, shutil; sys.path.insert(0,"../../lib"); import ofbench as B, numpy as np
from concurrent.futures import ThreadPoolExecutor
NS=[20,40,80,160]; DT={20:0.005,40:0.0025,80:0.00125,160:0.000625}
def mk(N):
    d="of/grid%d"%N; shutil.rmtree(d,ignore_errors=True); os.makedirs(d)
    for s in ("0","constant","system"): shutil.copytree("of/tutorial/cavity/"+s,d+"/"+s,ignore=shutil.ignore_patterns("polyMesh"))
    p=d+"/system/blockMeshDict"; t=open(p).read().replace("(20 20 1)","(%d %d 1)"%(N,N)); open(p,"w").write(t)
    B.of_set(d,"system/controlDict",deltaT=DT[N],endTime=0.3,writeControl="runTime",writeInterval=0.3)
    B.of_run("blockMesh",d); B.of_run("icoFoam",d); return N
if sys.argv[1]=="of":
    with ThreadPoolExecutor(4) as ex: print(list(ex.map(mk,NS)))
else:
    import torch; lid=torch.tensor([[1.,0.]],dtype=torch.float64,device="cuda")
    for N in NS[:3] if len(sys.argv)<3 else [int(sys.argv[2])]:
        c=B.Case("of/grid%d"%N); idx=B.block_cells([(N,N)])[0]; g=B.grid_from_cells(c,idx)
        for corr in (2,8):
            dom=B.pict_domain([g],0.01); b=dom.getBlock(0); b.CloseAllBoundaries(); b.CloseBoundary("+y",lid); dom.PrepareSolve()
            s=B.pict_sim(dom,DT[N],non_orthogonal=False,pressure_tol=1e-11,correctors=corr); B.advance(s,int(round(0.3/DT[N]))); np.savez("pict/grid%d_c%d.npz"%(N,corr),u=B.to_np(b.velocity)[0]); print(N,corr,flush=True)
