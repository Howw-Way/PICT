"""PICT on the planarPoiseuille (Stokes) tutorial: same y mesh, dt, source, initial state. x is periodic and the flow x-invariant.
Variants  half_*: tutorial domain, centreline = slip_update (velocity Dirichlet = adjacent cell of the PREVIOUS step, i.e. lagged by dt)
          full_*: mirrored channel 0 < y < 2 h (80 cells, walls on both sides), the symmetry is then exact without a boundary condition
          extrap_*: tutorial domain, centreline value extrapolated in time, 2 u^n - u^(n-1)"""
import sys, os, numpy as np
sys.path.insert(0, "../../lib"); import torch, PISOtorch, ofbench as B
os.makedirs("pict", exist_ok=True); NU, K, DT, NX = 0.1, 5.0, 5e-3, 4
def yfaces():
    c = B.Case("of/tutorial"); y = np.unique(np.round(c.points[:, 1], 11)); assert len(y) == 41; return y
def run(kind, pred, dt=DT, T=2.0, every=1, nx=NX, atol=1e-10, ptol=1e-9, yf=None, tag="", verbose=True):
    yf = yfaces() if yf is None else yf; ny = len(yf) - 1
    if kind == "full": yf = np.concatenate([yf, 2 - yf[-2::-1]])
    X, Y = np.meshgrid(0.2*np.arange(nx + 1) - 0.1, yf); dom = B.pict_domain([np.stack([X, Y])[None]], NU); b = dom.getBlock(0)
    b.CloseBoundary("-y"); b.CloseBoundary("+y")
    if kind != "full": b.getBoundary("+y").makeVelocityVarying()
    src = torch.zeros((1, 2, len(yf) - 1, nx), dtype=torch.float64, device="cuda"); src[:, 0] = K; b.setVelocitySource(src); dom.PrepareSolve()
    prep = {}; prev = [None]
    def centre(domain, **kw):
        v = b.velocity[:, :, -1:].clone(); v[:, 1] = 0; w = v if (kind == "half" or prev[0] is None) else 2*v - prev[0]
        prev[0] = v; b.getBoundary("+y").setVelocity(w.contiguous())
    if kind == "half": prep["PRE"] = lambda domain, **kw: B.slip_update(domain, [(0, "+y")])
    if kind == "extrap": prep["PRE"] = centre
    if pred: prep = B.add_pressure_predictor(prep)
    sim = B.pict_sim(dom, dt, prep_fn=prep, non_orthogonal=False, advection_tol=atol, pressure_tol=ptol)
    n = int(round(T/dt)); t, U, V, P, S = [0.0], [np.zeros(ny)], [0.0], [0.0], [0.0]
    for k in range(every, n + 1, every):
        B.advance(sim, every); u = B.to_np(b.velocity)[0]; p = B.to_np(b.pressure)[0, 0]
        t.append(k*dt); U.append(u[0, :ny].mean(-1)); V.append(np.abs(u[1]).max()); P.append(np.ptp(p)); S.append(max(np.ptp(u[0], axis=-1).max(), np.abs(u[0] - u[0, ::-1]).max() if kind == "full" else 0))
    name = "%s_%s%s" % (kind, "predictor" if pred else "stock", tag)
    np.savez_compressed("pict/%s.npz" % name, t=np.array(t), u=np.array(U), y=0.5*(yf[1:ny + 1] + yf[:ny]), yf=yf[:ny + 1], vmax=np.array(V), prange=np.array(P), xvar=np.array(S), dt=dt)
    if verbose: print("%-28s dt %.2e steps %5d u_last cell %.8f  |v|max %.1e  p range %.1e  x-variation/asymmetry %.1e" % (name, dt, n, U[-1][-1], max(V), max(P), max(S)), flush=True)
if __name__ == "__main__":
    for kind in ("half", "full", "extrap"):
        for pred in (0, 1): run(kind, pred)
        for r in (2, 4): run(kind, 0, dt=DT/r, every=r, tag="_dt%d" % r)
    run("full", 0, atol=1e-11, ptol=1e-10, tag="_tight")
    run("full", 0, T=25.0, every=50, tag="_long"); run("half", 0, T=25.0, every=50, tag="_long")
