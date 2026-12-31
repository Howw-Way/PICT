"""PICT on the OpenFOAM mesh. T' = T - TRef is passive scalar 0 (diffusivity nu/Pr), buoyancy g*beta*T' is a velocity source set with the new temperature (OpenFOAM's order: T, then momentum + pressure).
Variants: stock = PICT as shipped, predictor = with the pressure gradient in the momentum predictor. usage: run_pict.py name[:variant] ..."""
import sys; from common import *
import torch, PISOtorch
DEV, F64 = "cuda", torch.float64
def tt(a): return torch.as_tensor(np.ascontiguousarray(a), dtype=F64, device=DEV).contiguous()

def domain(mesh, nx, ny, U0, T0, nu=NU, alpha=ALPHA, T_floor=1.0, T_ceil=0.0, side="neumann", side_T=(0.0, 0.0)):
    c = B.Case(mesh); idx = B.block_cells([(nx, ny)])[0]; g = B.grid_from_cells(c, idx)
    dom = B.pict_domain([g], nu, scalars=1, scalar_viscosity=alpha, velocities=[U0]); b = dom.getBlock(0); b.setPassiveScalar(tt(T0)[None, None]); b.CloseAllBoundaries()
    for s, v in (("-y", T_floor), ("+y", T_ceil), ("-x", side_T[0]), ("+x", side_T[1])): b.getBoundary(s).setPassiveScalar(tt([[v]]))
    if side == "neumann":
        for s in ("-x", "+x"): b.getBoundary(s).setPassiveScalarType(PISOtorch.BoundaryConditionType.NEUMANN) # value = 0 = the normal derivative (adiabatic)
    dom.PrepareSolve(); return dom, b

def run(mesh, nx, ny, dt, t_end, out, variant="stock", beta=BETA, U0=None, T0=None, p0=None, t0=0.0, save_every=5.0, ptol=1e-12, atol=1e-13, correctors=2, buoyancy=True, corrector="FD", **kw):
    h = H/ny; U0 = np.stack([np.full((ny, nx), 1e-4), np.zeros((ny, nx))]) if U0 is None else U0; T0 = np.zeros((ny, nx)) if T0 is None else T0
    dom, b = domain(mesh, nx, ny, U0, T0, **kw)
    if p0 is not None: b.setPressure(tt(p0)[None, None]); dom.UpdateDomainData()
    zero = torch.zeros_like(b.passiveScalar)
    def buoy(domain, **k): bb = domain.getBlock(0); bb.setVelocitySource(torch.cat([zero, G*beta*bb.passiveScalar], 1).contiguous()); domain.UpdateDomainData()
    prep = {"PRE_VELOCITY_SETUP": [buoy]} if buoyancy else {}
    if variant == "predictor": prep = B.add_pressure_predictor(prep)
    sim = B.pict_sim(dom, dt, prep_fn=prep, non_orthogonal=False, pressure_tol=ptol, advection_tol=atol, correctors=correctors, corrector=corrector)
    n = int(round((t_end - t0)/dt)); ke = max(1, int(round(save_every/dt))); f = lambda x: B.to_np(x)[0].copy(); D = []; S = [(t0, T0, U0, f(b.pressure)[0])]; dg = diag(np.array([t0]), T0[None], U0[None], h); D.append(dg)
    for k in range(1, n + 1):
        B.advance(sim, 1); T, U = f(b.passiveScalar)[0], f(b.velocity); D.append(diag(np.array([t0 + k*dt]), T[None], U[None], h))
        if k % ke == 0 or k == n: S.append((t0 + k*dt, T, U, f(b.pressure)[0]))
    dg = {k: np.concatenate([d[k] for d in D]) for k in D[0]}; t = np.array([s[0] for s in S]); T, U, p = (np.array([s[i] for s in S]) for i in (1, 2, 3)); p = p - p.mean((1, 2), keepdims=True)
    dg["t_all"] = dg.pop("t"); save("pict_npz/" + out, t, T, U, p, h, dg=dg)
    print("%-24s t=%g rolls %s Nu floor %.5f ceil %.5f vol %.5f umax %.5f ke %.4e" % (out, t[-1], rolls_str(U[-1]), dg["nu_floor"][-1], dg["nu_ceil"][-1], dg["nu_vol"][-1], dg["umax"][-1], dg["ke"][-1]), flush=True)
    return dict(t=t, T=T, U=U, p=p, **{"d_" + k: v for k, v in dg.items()})

R = { # name: (mesh case, nx, ny, dt, end, save_every, beta)
 "tutorial": ("of/tutorial", 90, 10, 1, 1000, 1, BETA),
 "long":     ("of/tutorial", 90, 10, 1, 6000, 5, BETA),
}
if __name__ == "__main__":
    for a in sys.argv[1:]:
        n, v = a.split(":"); m, nx, ny, dt, te, w, beta = R[n]; run(m, nx, ny, dt, te, "%s_%s" % (n, v), v, beta, save_every=w)
