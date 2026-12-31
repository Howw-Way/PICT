"""usage: study_predictor.py N correctors(2|8) predictor(0|1)"""
import sys; sys.path.insert(0,"../../lib"); import torch, ofbench as B, numpy as np
N,corr,pred=map(int,sys.argv[1:]); lid=torch.tensor([[1.,0.]],dtype=torch.float64,device="cuda"); DT={20:0.005,40:0.0025,80:0.00125}[N]
c=B.Case("of/grid%d"%N); idx=B.block_cells([(N,N)])[0]; g=B.grid_from_cells(c,idx)
dom=B.pict_domain([g],0.01); b=dom.getBlock(0); b.CloseAllBoundaries(); b.CloseBoundary("+y",lid); dom.PrepareSolve()
s=B.pict_sim(dom,DT,prep_fn=B.add_pressure_predictor() if pred else None,non_orthogonal=False,pressure_tol=1e-11,correctors=corr); B.advance(s,int(round(0.3/DT)))
np.savez("pict/grid%d_c%d.npz"%(N,corr+100*pred),u=B.to_np(b.velocity)[0]); print(N,corr,pred,"done")
