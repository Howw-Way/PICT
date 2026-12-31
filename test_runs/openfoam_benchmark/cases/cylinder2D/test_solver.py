"""psolve.PressureLU against PICT's own solvers: same developed system, then 40 time steps; plus the pressure gradient of a linear field across all block connections"""
import signal; signal.alarm(420)
import time, torch, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl, run_pict as R, PISOtorch, cyl as C
r = R.Run("stock"); g = [torch.tensor([1.0, -0.7], dtype=torch.float64, device="cuda")]; xy = np.load("mesh.npz")["centres"][r.perm, :2]/C.D; nb = len(r.dom.getBlocks())
lin = torch.tensor(xy @ np.array([1.0, -0.7]), device="cuda"); r.dom.setPressureResult(lin.contiguous()); r.dom.UpdateDomainData(); G = R.B.to_np(PISOtorch.ComputePressureGradient(r.dom, False, 0)).reshape(2, -1); e = np.hypot(G[0] - 1, G[1] + 0.7)
o = 0
for k in C.NAMES: m = r.idx[k].size; q = e[o:o + m].reshape(r.idx[k].shape); print("  grad of a linear p, %-6s max error interior %.1e  x0 %.1e x1 %.1e y0 %.1e y1 %.1e" % (k, q[1:-1, 1:-1].max(), q[1:-1, 0].max(), q[1:-1, -1].max(), q[0, 1:-1].max(), q[-1, 1:-1].max())); o += m
r = R.Run("stock"); t = time.time(); R.B.advance(r.sim, 100); torch.cuda.synchronize(); print("100 steps LU: %.0f ms/step, %s" % ((time.time() - t)*10, r.lu.stats()), flush=True); z = {}; U0, p0 = r.fields(); out = r.outflow()
for name, kw in (("lu 1e-12", dict()), ("lu 1e-10", dict(lutol=1e-10)), ("bicg 1e-9", dict(solver="bicg", ptol=1e-9)), ("cg 1e-7", dict(solver="cg", ptol=1e-7)), ("cg 1e-6", dict(solver="cg", ptol=1e-6)), ("lu 1e-12, adv 1e-11", dict(atol=1e-11)), ("lu 1e-12, adv 1e-7", dict(atol=1e-7))):
    q = R.Run("stock", U0=U0, p0=p0, Uout=out, **kw); torch.cuda.synchronize(); t = time.time(); R.B.advance(q.sim, 40); torch.cuda.synchronize(); t = (time.time() - t)/40*1e3; U, p = q.fields(); F = q.forces(); z.setdefault("ref", (U, p, F)); Ur, pr, Fr = z["ref"]
    print("%-20s %.0f ms/step   |U - ref|/U0 max %.1e rms %.1e   |p - ref|/U0^2 max %.1e   Cd %.8f (%.1e)  %s" % (name, t, np.abs(U - Ur).max()/C.U0, np.sqrt(((U - Ur)**2).mean())/C.U0, np.abs(p - p.mean() - pr + pr.mean()).max()/C.U0**2, F[0] + F[2], (F - Fr)[[0, 2]].sum(), q.lu.stats() if q.lu else ""), flush=True)
