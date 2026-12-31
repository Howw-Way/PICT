"""PICT runs of the porousBlockage case on the OpenFOAM mesh. usage: run_pict.py <run> [<run> ...], run = <openfoam run>:<variant>[:<darcy>[:<extra>...]]
openfoam run: name in run_of.RUNS (gives D, dt, end time, refinement, start perturbation); PICT always has central advection and an advective outflow.
variant: stock | pred (pressure gradient in the momentum predictor)
darcy:   of  (default) linearisation of OpenFOAM's DarcyForchheimer: 3k implicit (matrix diagonal), +2k*U^n explicit, k = nu*D
         imp fully implicit k;  exp explicit source -k*U^n;  scl source scaled by 1/(1+k*dt), the 'semi-implicit' form that is inconsistent at steady state
extra:   lust  deferred correction source that turns the central advection into LUST (0.75 linear + 0.25 linearUpwind), an EXTENSION of PICT
         tol10 10x tighter tolerances;  dt2 half the time step;  endT shorter end time T
         slipx boundary value of the symmetry planes extrapolated in time (2u^n - u^(n-1)) instead of the lagged u^n of lib slip_update
         zg  zero-gradient outflow (wave speed -> infinity, flux balanced) instead of the advective one"""
import sys, os, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "../../lib")); sys.path.insert(0, HERE)
import torch, PISOtorch, PISOtorch_simulation as S, ofbench as B, run_of
dev = "cuda"; f64 = torch.float64

START, BUDGET = time.time(), float(os.environ.get("BUDGET", 240)) # one job stops after BUDGET s with a checkpoint, batch.sh queues it again
def sync(f):
    with open(f) as h: os.fsync(h.fileno())

def lust_source(u, ub, h):
    """-(div(phi u)_LUST - div(phi u)_linear) on a uniform grid, u [1,2,ny,nx], ub: boundary values (left, right, bottom, top)"""
    L, Rr, Bo, T = ub
    fx = torch.cat([L, 0.5*(u[..., 1:] + u[..., :-1]), Rr], -1); fy = torch.cat([Bo, 0.5*(u[..., 1:, :] + u[..., :-1, :]), T], -2)
    gx = (fx[..., 1:] - fx[..., :-1])/h; gy = (fy[..., 1:, :] - fy[..., :-1, :])/h # Gauss linear gradient
    px = fx[:, :1]; py = fy[:, 1:2]
    dx = torch.zeros_like(fx); dy = torch.zeros_like(fy)
    up = torch.where(px[..., 1:-1] > 0, u[..., :-1] + 0.5*h*gx[..., :-1], u[..., 1:] - 0.5*h*gx[..., 1:]); dx[..., 1:-1] = 0.25*(up - fx[..., 1:-1])*px[..., 1:-1]
    up = torch.where(py[..., 1:-1, :] > 0, u[..., :-1, :] + 0.5*h*gy[..., :-1, :], u[..., 1:, :] - 0.5*h*gy[..., 1:, :]); dy[..., 1:-1, :] = 0.25*(up - fy[..., 1:-1, :])*py[..., 1:-1, :]
    return -((dx[..., 1:] - dx[..., :-1]) + (dy[..., 1:, :] - dy[..., :-1, :]))/h

def run(spec, ptol=1e-10, atol=1e-11, outvel=1.0):
    name, var, *ex = spec.split(":"); r = dict(run_of.RUNS[name]); darcy = ([e for e in ex if e in ("of", "imp", "exp", "scl")] or ["of"])[0]
    dt = r["dt"]*(0.5 if "dt2" in ex else 1); D = r["D"]
    if "zg" in ex: outvel = 1e9
    for e in ex:
        if e.startswith("end"): r["end"] = float(e[3:])
    if "tol10" in ex: ptol, atol = ptol/10, atol/10
    c = B.Case(os.path.join(HERE, "of", name)); n = r["n"]; nu = r["nu"]
    idx = run_of.pub_idx() if r["mesh"] else B.block_cells([(64*n, 32*n)])[0]
    ny, nx = idx.shape; g = B.grid_from_cells(c, idx)
    zone = np.zeros(c.n_cells, bool); zone[run_of.zone_cells(c.path)] = True; m = torch.as_tensor(zone[idx], device=dev)[None, None].to(f64)
    x, y = c.centres[:, 0], c.centres[:, 1]; V = torch.as_tensor(c.volumes[idx]/0.2, device=dev)
    U0 = np.stack([np.ones((ny, nx)), r["eps"]*np.exp(-((x - 1.5)**2 + y**2)/0.25)[idx]])
    dom = B.pict_domain([g], nu, velocities=[U0]); b = dom.getBlock(0); one = torch.tensor([[1.0, 0.0]], dtype=f64, device=dev)
    for s in ("-x", "+x", "-y", "+y"): b.CloseBoundary(s, one)
    for s in ("+x", "-y", "+y"): b.getBoundary(s).makeVelocityVarying()
    dom.PrepareSolve(); kap = nu*D
    out = lambda: b.getBoundary("+x"); wave = torch.tensor([[outvel, 0.0]], dtype=f64, device=dev)
    old = {}
    def pre(domain, time_step, **kw):
        B.slip_update(domain, [(0, "-y"), (0, "+y")])
        if "slipx" in ex:
            for s in ("-y", "+y"):
                q = b.getBoundary(s); new = q.velocity.clone(); q.setVelocity((2*new - old.get(s, new)).contiguous()); old[s] = new
        S.update_advective_boundaries(domain, [out()], wave, time_step.cuda(), tol=1e-11)
    h = 0.125/n
    def source(domain, **kw):
        u = b.velocity
        s = {"of": 2*kap, "imp": 0.0, "exp": -kap, "scl": -kap/(1 + kap*dt)}[darcy]*m*u
        if "lust" in ex:
            ub = [one.view(1, 2, 1, 1).expand(1, 2, ny, 1), out().velocity.view(1, 2, ny, 1), b.getBoundary("-y").velocity.view(1, 2, 1, nx), b.getBoundary("+y").velocity.view(1, 2, 1, nx)]
            s = s + lust_source(u, ub, h)
        b.setVelocitySource(s.contiguous()); domain.UpdateDomainData()
    imp = {"of": 3*kap, "imp": kap}.get(darcy, 0.0); cache = {}
    def matrix(domain, **kw): # adds the implicit resistance to the diagonal of the momentum matrix C and to A (used by H/A and the pressure matrix)
        C = domain.C
        if "d" not in cache:
            row = C.row.long(); ri = torch.repeat_interleave(torch.arange(len(row) - 1, device=dev), row[1:] - row[:-1]); cache["d"] = torch.nonzero(C.index.long() == ri)[:, 0]
            assert len(cache["d"]) == nx*ny; cache["m"] = imp*m.reshape(-1)
        v = C.value.clone(); v[cache["d"]] += cache["m"]; C.setValue(v); domain.setA((domain.A + cache["m"]).contiguous()); domain.UpdateDomainData()
    prep = {"PRE": [pre], "PRE_VELOCITY_SETUP": [source]}
    if imp: prep["POST_VELOCITY_SETUP"] = [matrix]
    if var == "pred": prep = B.add_pressure_predictor(prep)
    sim = B.pict_sim(dom, dt, prep_fn=prep, non_orthogonal=False, pressure_tol=ptol, advection_tol=atol)
    N = int(round(r["end"]/dt)); ev = int(round(r["every"]/dt)); nf = N//ev + 1; dtp = np.float64 if n == 1 and r["end"] <= 100 else np.float32
    U = np.zeros((nf, c.n_cells, 2), dtp); P = np.zeros((nf, c.n_cells), np.float32); F = []; pr = []; bal = []
    pp = [(1.5625, 0.0625), (1.5625, -0.0625), (3.0625, 0.0625), (3.0625, -0.0625), (4.5625, 0.0625), (4.5625, -0.0625)]
    order = [int(np.argmin((x[idx] - a)**2 + (y[idx] - q)**2)) for a, q in pp]; order = torch.as_tensor(order, device=dev)
    def rec(k): U[k][idx] = np.moveaxis(B.to_np(b.velocity)[0], 0, -1); P[k][idx] = B.to_np(b.pressure)[0, 0]
    tag = spec.replace(":", "_"); os.makedirs(HERE + "/pict_npz", exist_ok=True); fin = HERE + "/pict_npz/%s.npz" % tag; ck = HERE + "/pict_npz/%s.ckpt.pt" % tag; k0 = 0; wall = 0.0
    if os.path.exists(fin): return
    wev = max(1, int(round(0.05/dt))); W = [] # fields of the last 10 time units every 0.05, for the comparison at equal phase
    bs = [b.getBoundary(s) for s in ("+x", "-y", "+y")]
    if os.path.exists(ck): # restart after a crash: state = velocity, pressure, varying boundary velocities
        st = torch.load(ck); k0, wall = st["k"], st["wall"]; b.setVelocity(st["u"].contiguous()); b.setPressure(st["p"].contiguous())
        for q, v in zip(bs, st["b"]): q.setVelocity(v.contiguous())
        dom.UpdateDomainData(); U[:], P[:] = st["U"], st["P"]; F, pr, bal = st["F"], st["pr"], st["bal"]; old.update(st.get("old", {})); W = st.get("W", []); print(spec, "restarted at step", k0, flush=True)
    else: rec(0)
    t0 = time.time() - wall
    for k in range(k0 + 1, N + 1):
        B.advance(sim, 1); F.append(kap*(b.velocity[0]*m[0]*V).sum((1, 2))); pr.append(b.velocity[0].reshape(2, -1)[:, order].T.clone())
        if k % 20 == 0 or k == N: bal.append(torch.stack([dom.GetBoundaryFluxBalance().reshape(-1)[0], PISOtorch.ComputeVelocityDivergence(dom).abs().max()]))
        if k % ev == 0: rec(k//ev)
        if k*dt >= r["end"] - 10 - 1e-9 and k % wev == 0: W.append((k*dt, B.to_np(b.velocity)[0].astype(np.float32), B.to_np(b.pressure)[0, 0].astype(np.float32)))
        if k < N and (time.time() - START > BUDGET or k % 4000 == 0):
            torch.save(dict(k=k, wall=time.time() - t0, u=b.velocity, p=b.pressure, b=[q.velocity for q in bs], old=old, U=U, P=P, F=F, pr=pr, bal=bal, W=W), ck + ".tmp"); sync(ck + ".tmp"); os.replace(ck + ".tmp", ck)
            if time.time() - START > BUDGET: print("%s stopped at step %d of %d" % (spec, k, N), flush=True); sys.exit(3)
    F = B.to_np(torch.stack(F)); pr = B.to_np(torch.stack(pr)); bal = B.to_np(torch.stack(bal))
    Uw = np.zeros((len(W), c.n_cells, 2), np.float32); Pw = np.zeros((len(W), c.n_cells), np.float32)
    for q, (_, a, e) in enumerate(W): Uw[q][idx] = np.moveaxis(a, 0, -1); Pw[q][idx] = e
    np.savez_compressed(fin + ".tmp.npz", tw=np.array([a[0] for a in W]), Uw=Uw, pw=Pw, t=np.arange(nf)*r["every"], U=U, p=P, zone=np.nonzero(zone)[0], x=x, y=y, V=c.volumes, th=np.arange(1, N + 1)*dt, Fx=F[:, 0], Fy=F[:, 1], probeU=pr, balance=bal, wall=time.time() - t0)
    sync(fin + ".tmp.npz"); os.replace(fin + ".tmp.npz", fin); os.path.exists(ck) and os.remove(ck)
    i = np.arange(1, N + 1)*dt > r["end"] - 40
    print("%-34s cells %6d steps %6d  %.1f s  Fx mean %.4f  Fy rms %.4f  flux bal %.1e  div %.1e" % (spec, c.n_cells, N, time.time() - t0, F[i, 0].mean(), F[i, 1].std(), np.abs(bal[:, 0]).max(), np.abs(bal[:, 1]).max()), flush=True)
if __name__ == "__main__":
    for s in sys.argv[1:]: run(s)
