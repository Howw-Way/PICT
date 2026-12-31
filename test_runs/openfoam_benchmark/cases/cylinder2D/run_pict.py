"""PICT on the mesh of the cylinder2D tutorial, in restartable chunks (one call = one chunk, run_pict.sh loops until t_end).
usage: run_pict.py <stock|predictor> <tutorial|extension> <t_end> [chunk=2000 steps] [every=10 s between recorded states] [from=0 first recorded time] [dt] [ptol] [atol] [tag] [slip=lag|extrap: symmetry wall value] [solver=lu|cg|bicg] [lutol] [hterm=1: diagnostic, see corner_term]
tutorial: from the uniform initial field. extension: from the t=200 s state of the tutorial run + the common perturbation.
PICT runs in units of D and U0 (same Re and dt U0/D); everything outside of Run is SI. ptol, atol: residual norms in these units (one cell face carries a flux of about 0.03..0.07).
Files: pict/<phase>_<variant><tag>/<step>.npz with the final state of the chunk, forces of every step and the recorded fields. Exit code 3 = t_end not reached yet."""
import sys, os, time, glob, numpy as np
import torch, cyl as C, ofbench as B, psolve, PISOtorch, PISOtorch_simulation as S
dev, f64 = torch.device("cuda"), torch.float64; PTOL, ATOL = 1e-8, 1e-9

class Run:
    def __init__(self, variant, dt=C.DT, ptol=PTOL, atol=ATOL, U0=None, p0=None, Uout=None, hterm=False, slip="lag", slip_prev=None, solver="lu", lutol=1e-12):
        self.idx = C.index_blocks(); names = C.NAMES; z = np.load("grids.npz"); g = {k: z[k]/C.D for k in names}; n = self.n = sum(i.size for i in self.idx.values()) # grids checked by check_mesh.py
        if U0 is None: U0 = np.tile([C.U0, 0.0], (n, 1))
        self.dom = B.pict_domain([g[k] for k in names], C.NU/(C.U0*C.D), names=names, velocities=[np.moveaxis(U0[self.idx[k]]/C.U0, -1, 0) for k in names])
        bl = self.bl = dict(zip(names, self.dom.getBlocks())); num = {k: i for i, k in enumerate(names)}; uin = torch.tensor([[1.0, 0.0]], dtype=f64, device=dev)
        for a, sa, b, sb, ax in C.CONN: bl[a].ConnectBlock(sa, bl[b], sb, ax)
        for b, s in C.WALL: bl[b].CloseBoundary(s)
        for b, s in C.INLET: bl[b].CloseBoundary(s, uin)
        for b, s in C.SLIP: bl[b].CloseBoundary(s, uin); bl[b].getBoundary(s).makeVelocityVarying()
        for k, (b, s) in enumerate(C.OUTLET):
            bl[b].CloseBoundary(s, uin); q = bl[b].getBoundary(s); q.makeVelocityVarying()
            if Uout is not None: q.setVelocity(torch.as_tensor(Uout[k]/C.U0, dtype=f64, device=dev).contiguous())
        self.slips = [(num[b], s) for b, s in C.SLIP]; B.slip_update(self.dom, self.slips)
        self.outs = [bl[b].getBoundary(s) for b, s in C.OUTLET]
        S.balance_boundary_fluxes(self.dom, self.outs, tol=1e-14); self.dom.PrepareSolve()
        self.perm = np.concatenate([self.idx[k].ravel() for k in names]) # PICT flat order -> OpenFOAM cell
        self.wU, self.wp = [torch.as_tensor(w[..., self.perm], dtype=f64, device=dev) for w in C.force_weights(None, self.idx)]; self.wU *= C.U0; self.wp *= C.U0**2
        self.slip_prev = None if slip_prev is None else [torch.as_tensor(v/C.U0, dtype=f64, device=dev) for v in slip_prev]
        def slip_walls(domain): # tangential velocity of the wall cell at the old time level (lag, lib slip_update) or extrapolated to the new one, 2 u^n - u^(n-1)
            if slip == "lag": return B.slip_update(domain, self.slips)
            cur = []
            for b, s in C.SLIP: v = bl[b].velocity.narrow(2, 0 if s[0] == "-" else bl[b].velocity.size(2) - 1, 1).clone(); v[:, 1] = 0; cur.append(v)
            for (b, s), v, o in zip(C.SLIP, cur, self.slip_prev or cur): bl[b].getBoundary(s).setVelocity((2*v - o).contiguous())
            self.slip_prev = cur
        def pre(domain, time_step, **kw):
            S.update_advective_boundaries(domain, [bl[b].getBoundary(s) for b, s in C.OUTLET], uin, time_step.cuda(), tol=1e-14); slip_walls(domain)
            if hterm: [b.setVelocitySource(torch.zeros_like(b.velocity)) for b in domain.getBlocks()]
        fn = {"PRE": pre}
        if hterm: S.append_prep_fn(fn, "POST_VELOCITY_SETUP", self.corner_term)
        if variant == "predictor": fn = B.add_pressure_predictor(fn)
        if p0 is not None: # the last pressure enters the next step through the deferred non-orthogonal terms (and the predictor variant)
            p0 = torch.as_tensor(p0[self.perm]/C.U0**2, dtype=f64, device=dev); o = 0
            for b in self.dom.getBlocks(): m = b.pressure.numel(); b.setPressure(p0[o:o + m].reshape(b.pressure.shape).contiguous()); o += m
            self.dom.UpdateDomainData(); self.dom.setPressureResult(p0.contiguous()); self.dom.UpdateDomainData()
        self.sim = B.pict_sim(self.dom, dt*C.U0/C.D, prep_fn=fn, pressure_tol=ptol, advection_tol=atol); self.dt = dt; self.lu = None; assert solver in ("lu", "cg", "bicg")
        if solver == "lu": self.lu = psolve.PressureLU(lutol); self.sim.scipy_solve_pressure = True; self.sim.linear_solve_scipy = self.lu # ptol is then only the limit of PICT's boundary flux check
        self.sim.pressure_use_BiCG = solver == "bicg"
    def corner_term(self, domain, time_step, no_step=0, **kw):
        """DIAGNOSTIC for the corrector's missing non-orthogonal corner terms: N = explicit corner part of the predictor diffusion; it is passed to the corrector's
        H operator as a velocity source while the predictor right-hand side stays unchanged. PICT itself is not modified."""
        full = domain.velocityRHS.clone(); flags = 1 | 16 # DIRECT_MATRIX | CENTER_MATRIX, without DIAGONAL_RHS (8)
        PISOtorch.SetupAdvectionVelocity(domain, time_step, flags, False); N = (full - domain.velocityRHS).view(2, -1); o = 0
        for b in domain.getBlocks():
            m = b.velocity[0, 0].numel(); b.setVelocitySource(N[:, o:o + m].reshape(b.velocity.shape).contiguous()); o += m
        domain.setVelocityRHS(full); domain.UpdateDomainData(); self.N = N
    def flat(self):
        b = self.dom.getBlocks(); return torch.cat([x.velocity[0].reshape(2, -1) for x in b], 1), torch.cat([x.pressure[0, 0].reshape(-1) for x in b])
    def forces(self):
        U, p = self.flat(); return torch.cat([torch.einsum("fcn,cn->f", self.wU, U), torch.einsum("fn,n->f", self.wp[:2], p), torch.einsum("fn,n->f", self.wp[2:], p)]) # visc x,y; p x,y; p extrapolated x,y
    def fields(self, dtype=np.float64):
        U, p = self.flat(); Uo = np.zeros((self.n, 2), dtype); po = np.zeros(self.n, dtype); Uo[self.perm] = B.to_np(U).T*C.U0; po[self.perm] = B.to_np(p)*C.U0**2; return Uo, po
    def outflow(self): return [B.to_np(b.velocity)*C.U0 for b in [self.bl[b].getBoundary(s) for b, s in C.OUTLET]]
    def mass(self): return float(self.dom.GetBoundaryFluxBalance().abs().max())

if __name__ == "__main__":
    pos = [a for a in sys.argv[1:] if "=" not in a]; opt = dict(a.split("=") for a in sys.argv[1:] if "=" in a); variant, phase, tend = pos[0], pos[1], float(pos[2]); tw = time.time()
    dt = float(opt.get("dt", C.DT)); kw = dict(dt=dt, ptol=float(opt.get("ptol", PTOL)), atol=float(opt.get("atol", ATOL)), hterm=opt.get("hterm", "0") == "1", slip=opt.get("slip", "lag"), solver=opt.get("solver", "lu"), lutol=float(opt.get("lutol", 1e-12)))
    d = "pict/%s_%s%s" % (phase, variant, opt.get("tag", "")); os.makedirs(d, exist_ok=True); every, tf, chunk = float(opt.get("every", 10)), float(opt.get("from", 0)), int(opt.get("chunk", 2000))
    files = sorted(glob.glob(d + "/???????.npz")); t0 = 0.0 if phase == "tutorial" else 200.0
    if files: z = np.load(files[-1]); s0 = int(z["step"]); r = Run(variant, U0=z["Uend"], p0=z["pend"], Uout=[z["out%d" % k] for k in range(3)], slip_prev=[z["slip%d" % k] for k in range(len(C.SLIP))] if "slip0" in z.files else None, **kw)
    elif phase == "tutorial": s0 = 0; r = Run(variant, **kw)
    else:
        z = np.load(sorted(glob.glob("pict/tutorial_%s/???????.npz" % variant))[-1]); assert abs(z["tend"] - 200) < 1e-6; s0 = 0
        r = Run(variant, U0=z["Uend"] + C.perturbation(np.load("mesh.npz")["centres"]), p0=z["pend"], Uout=[z["out%d" % k] for k in range(3)], **kw)
    N = int(round((tend - t0)/dt)); n = min(chunk, N - s0); k = int(round(every/dt)); F = torch.zeros((n, 6), dtype=f64, device=dev); T, US, PS, dty = [], [], [], np.float64 if phase == "tutorial" else np.float32
    torch.cuda.synchronize(); t1 = time.time()
    for i in range(1, n + 1):
        B.advance(r.sim, 1); F[i - 1] = r.forces(); q = s0 + i
        if q % k == 0 and t0 + q*dt >= tf - 1e-9: U, p = r.fields(dty); T.append(t0 + q*dt); US.append(U); PS.append(p)
    U, p = r.fields(); F = B.to_np(F); q = s0 + n; assert np.isfinite(F).all()
    out = "%s/%07d.npz" % (d, q); np.savez(out + ".tmp.npz", step=q, tend=t0 + q*dt, t=np.array(T), U=np.array(US), p=np.array(PS), tf=t0 + dt*(s0 + 1 + np.arange(n)), F=F, mass=r.mass(), Uend=U, pend=p, wall=time.time() - t1,
        **{"out%d" % j: o for j, o in enumerate(r.outflow())}, **{"slip%d" % j: B.to_np(o)*C.U0 for j, o in enumerate(r.slip_prev or [])}); fd = os.open(out + ".tmp.npz", os.O_RDONLY); os.fsync(fd); os.close(fd); os.replace(out + ".tmp.npz", out)
    print("%s step %d/%d t %.2f  %.1f ms/step (start-up %.0f s)  Cd %.5f Cl %.3e mass %.1e" % (d, q, N, t0 + q*dt, (time.time() - t1)/n*1e3, t1 - tw, F[-1, 0] + F[-1, 2], F[-1, 1] + F[-1, 3], r.mass()), r.lu.stats() if r.lu else "", flush=True)
    sys.exit(3 if q < N else 0)
