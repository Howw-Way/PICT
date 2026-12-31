"""PICT runs matching run_of.py: one periodic block, same uniform mesh, dt, initial field, force. variant 'stock' = PICT as shipped, 'predictor' = with the pressure gradient in the momentum predictor.
-> pict/<name>_<variant>.npz (same keys as of/<name>.npz).   usage: run_pict.py [-big] [name ...]"""
import time
from common import *
import torch
from run_of import tg2d, tg3d
os.makedirs("pict", exist_ok=True)
def vertices(N): g = np.linspace(0, 1, N + 1); z, y, x = np.meshgrid(g, g, g, indexing="ij"); return np.stack([x, y, z])[None]

def run(name, variant, init, dt=DT, t1=10.0, nu=NU, stride=1, force=None, ptol=1e-11, atol=1e-12, tag="", **kw):
    t0 = time.time(); N = init.shape[-1]; prep = {}
    dom = B.pict_domain([vertices(N)], nu, dims=3, velocities=[init]); dom.PrepareSolve(); b = dom.getBlock(0)
    if force is not None:
        F = torch.as_tensor(force, dtype=torch.float64, device="cuda")
        def src(domain, total_step, **k): b.setVelocitySource(F[int(total_step)][None].contiguous()); domain.UpdateDomainData()
        prep["PRE_VELOCITY_SETUP"] = [src]
    if variant == "predictor": prep = B.add_pressure_predictor(prep)
    sim = B.pict_sim(dom, dt, prep_fn=prep, non_orthogonal=False, pressure_tol=ptol, advection_tol=atol, **kw)
    n = int(round(t1/dt)); r = {k: [] for k in ("t", "U", "p", "t_all", "k", "eps_h", "eps_s", "enstrophy", "umean")}
    def rec(i):
        fields = i % stride == 0
        if N > 16 and not fields: return # diagnostics of the large runs at the output times only
        u = B.to_np(b.velocity)[0]; r["t_all"].append(i*dt); r["k"].append(tke(u)); r["eps_h"].append(eps_h(u, nu)); r["eps_s"].append(eps_s(u, nu)); r["enstrophy"].append(enstrophy(u)); r["umean"].append(u.mean((1, 2, 3)))
        if fields: q = B.to_np(b.pressure)[0, 0]; r["U"].append(u.copy()); r["p"].append(q - q.mean()); r["t"].append(i*dt)
    rec(0)
    for i in range(1, n + 1): B.advance(sim, 1); rec(i)
    np.savez_compressed("pict/%s_%s%s.npz" % (name, variant, tag), **{k: np.array(v) for k, v in r.items()})
    print("%-22s %-10s%-6s steps %4d  k(0) %.5e k(end) %.5e  %.0f s" % (name, variant, tag, n, r["k"][0], r["k"][-1], time.time() - t0), flush=True)

if __name__ == "__main__":
    U0 = read_field("of/tutorial/0/U"); F = np.load("of/ext_force.npz")["force"]
    R = {}
    for v in ("stock", "predictor"):
        R["unforced_" + v] = lambda v=v: run("unforced", v, U0, t1=5.0)
        R["forced_" + v] = lambda v=v: run("forced", v, U0, force=F, stride=2)
        for tag, pt in (("_tol10", 1e-10), ("_tol12", 1e-12), ("_tol9", 1e-9)):
            R["unforced_" + v + tag] = lambda v=v, tag=tag, pt=pt: run("unforced", v, U0, t1=5.0, ptol=pt, atol=pt/10, tag=tag)
            R["forced_" + v + tag] = lambda v=v, tag=tag, pt=pt: run("forced", v, U0, force=F, stride=2, ptol=pt, atol=pt/10, tag=tag)
        for m in (2, 4, 8): R["dt%d_%s" % (m, v)] = lambda m=m, v=v: run("ref_dt%d" % m, v, U0, t1=1.0, dt=DT/m, stride=m*4)
        for N in (32, 64): R["n%d_%s" % (N, v)] = lambda N=N, v=v: run("ref_n%d" % N, v, resample(U0, N), t1=1.0, dt=DT/8, stride=32 if N == 64 else 16, ptol=1e-12)
        R["tg2d_" + v] = lambda v=v: run("tg2d", v, tg2d(16)[0], t1=2.0, ptol=1e-10)
        R["tg2d_n32_" + v] = lambda v=v: run("tg2d_n32", v, tg2d(32)[0], t1=2.0, dt=DT/4, stride=4, ptol=1e-11)
        R["tg3d_n32_" + v] = lambda v=v: run("tg3d_n32", v, tg3d(32)[0], t1=1.6, dt=0.005, stride=4, nu=1/(P2*100), ptol=1e-10)
        R["tg3d_n64_" + v] = lambda v=v: run("tg3d_n64", v, tg3d(64)[0], t1=1.6, dt=0.0025, stride=8, nu=1/(P2*100), ptol=1e-11)
    big = [k for k in R if "n64" in k]
    for k in (sys.argv[1:] or [k for k in R if k not in big]): R[k]()
