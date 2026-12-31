"""Extension: Re=100 cavity from rest to t=2.5 (steady) on N x N, Courant number as in the tutorial. usage: study_re100.py of N | pict N predictor(0|1) [steps per call]"""
import sys, os, shutil; sys.path.insert(0, "../../lib"); import ofbench as B, numpy as np
N = int(sys.argv[2]); dt = 0.1/N; d = "of/re100_%d" % N; T = 2.5
if sys.argv[1] == "of":
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    for s in ("0", "constant", "system"): shutil.copytree(B.TUTORIALS + "/incompressible/icoFoam/cavity/cavity/" + s, d + "/" + s)
    p = d + "/system/blockMeshDict"; t = open(p).read().replace("(20 20 1)", "(%d %d 1)" % (N, N)); open(p, "w").write(t)
    B.of_set(d, "system/controlDict", deltaT=dt, endTime=T, writeControl="runTime", writeInterval=T/2, writePrecision=12); B.of_set(d, "constant/transportProperties", nu=0.001)
    B.of_run("blockMesh", d); B.of_run("icoFoam", d); c = B.Case(d)
    print("OF", N, "last change", np.abs(c.field(T, "U") - c.field(T/2, "U")).max())
else:
    import torch; pred = int(sys.argv[3]); c = B.Case(d); idx = B.block_cells([(N, N)])[0]
    dom = B.pict_domain([B.grid_from_cells(c, idx)], 0.001); b = dom.getBlock(0); b.CloseAllBoundaries(); b.CloseBoundary("+y", torch.tensor([[1., 0.]], dtype=torch.float64, device="cuda")); dom.PrepareSolve()
    # restartable: at most CHUNK steps per call (state in pict/_state_*.npz), so that the GPU lock is released every few minutes
    s = B.pict_sim(dom, dt, prep_fn=B.add_pressure_predictor() if pred else None, non_orthogonal=False, pressure_tol=1e-10); n = int(round(T/dt)); f = "pict/_state_%d_%d.npz" % (N, pred); k = 0; tc = lambda a: torch.as_tensor(a, device="cuda").contiguous()
    if os.path.exists(f): z = np.load(f); k = int(z["k"]); b.setVelocity(tc(z["u"])); b.setPressure(tc(z["p"])); dom.UpdateDomainData()
    m = min(n - 20 - k, int(sys.argv[4]) if len(sys.argv) > 4 else n)
    if m > 0: B.advance(s, m); k += m; np.savez(f, k=k, u=B.to_np(b.velocity), p=B.to_np(b.pressure)); print("steps", k, "of", n, flush=True)
    if k >= n - 20:
        u0 = B.to_np(b.velocity)[0]; B.advance(s, 20); u = B.to_np(b.velocity)[0]; np.savez("pict/re100_%d_%d.npz" % (N, pred), u=u); os.remove(f); print("PICT", N, pred, "change over last 20 steps", np.abs(u - u0).max())
