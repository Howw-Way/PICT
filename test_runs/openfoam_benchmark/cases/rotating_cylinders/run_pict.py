"""PICT on the rotatingCylinders mesh: 4 blocks connected to a ring (:ring = one block closed on itself through its periodic side), inner wall velocity omega x r at the
OpenFOAM face centres, outer wall at rest, non_orthogonal=True.
usage: run_pict.py name n variant dt T [key=value ...] [-- name n variant ...]   (all runs: q.sh)
Restartable: velocity, pressure and the recorded data go to pict/ckpt_<name>.npz (fsync) every CHUNK s; a job stops after BUDGET s with exit code 3 and continues when called again.
variant stock|predictor;  keys: ring=1 init=exact|rest ptol= atol= every= tdense= c= (correctors)"""
import sys, os, time, numpy as np
from geom import *
import torch, PISOtorch
os.makedirs("pict", exist_ok=True); START, CHUNK, BUDGET = time.time(), 60, float(os.environ.get("BUDGET", 180))
def save(path, **kw): # atomic and on disk before the name is valid
    with open(path + ".tmp", "wb") as f: np.savez(f, **kw); f.flush(); os.fsync(f.fileno())
    os.replace(path + ".tmp", path)
MESH = {20: "of/simple20", 40: "of/tutorial", 80: "of/simple80", 160: "of/simple160"}
def run(name, n, variant, dt, T, ring_=0, init="rest", ptol=1e-8, atol=1e-7, every=10, tdense=0.5, c=2):
    case = B.Case(MESH[n]); D = Diag(case); idx = [ring(n)] if ring_ else blocks(n); grids = [B.grid_from_cells(case, i) for i in idx]
    V0 = E.u_steady(D.r)[:, None]*D.et if init == "exact" else np.zeros((case.n_cells, 2))
    dom = B.pict_domain(grids, E.NU, velocities=[np.moveaxis(V0[i], -1, 0) for i in idx]); bl = dom.getBlocks()
    o, x, a, d, Uw = D.w["innerWall"]; wall = np.full((case.n_cells, 2), np.nan); wall[o] = Uw
    for b, i in zip(bl, idx):
        b.CloseBoundary("-y", torch.tensor(np.ascontiguousarray(wall[i[0]].T[None, :, None]), device="cuda").contiguous()); b.CloseBoundary("+y")
    if not ring_:
        for i, j in ((1, 0), (0, 3), (3, 2), (2, 1)): bl[i].ConnectBlock("+x", bl[j], "-x", "-y")
    dom.PrepareSolve(); sim = B.pict_sim(dom, dt, prep_fn=B.add_pressure_predictor() if variant == "predictor" else None, non_orthogonal=True, pressure_tol=ptol, advection_tol=atol, correctors=c)
    N = int(round(T/dt)); t, U, p, tq = [0.0], [V0.astype(np.float32)], [np.zeros(case.n_cells, np.float32)], []; t0 = time.time()
    def get():
        u, q = np.zeros((case.n_cells, 2)), np.zeros(case.n_cells)
        for b, i in zip(bl, idx): u[i] = np.moveaxis(B.to_np(b.velocity)[0], 0, -1); q[i] = B.to_np(b.pressure)[0, 0]
        return u, q
    k, ck, tc = 0, "pict/ckpt_%s.npz" % name, time.time()
    if os.path.exists(ck):
        z = np.load(ck); k = int(z["k"]); t, U, p, tq = list(z["t"]), list(z["U"]), list(z["p"]), [list(a) for a in z["torque"]]; assert z["dt"] == dt; print(name, "restart at step", k, flush=True)
        for b, i in zip(bl, idx): b.setVelocity(torch.tensor(np.ascontiguousarray(np.moveaxis(z["u"][i], -1, 0)[None]), device="cuda").contiguous()); b.setPressure(torch.tensor(np.ascontiguousarray(z["q"][i][None, None]), device="cuda").contiguous())
        dom.UpdateDomainData()
    k0 = k
    while k < N:
        m = every if k*dt < tdense - 1e-9 else 10*every; m = min(m, N - k); B.advance(sim, m); k += m; u, q = get(); t.append(k*dt); U.append(u.astype(np.float32)); p.append(q.astype(np.float32))
        tq.append([k*dt, D.torque(u, "innerWall"), D.torque(u, "outerWall"), D.ang(u)])
        if len(tq) % 50 == 0: print(name, "t %.4f torque in %.4f out %.4f  %.0f ms/step" % (k*dt, tq[-1][1], tq[-1][2], 1e3*(time.time() - t0)/(k - k0)), flush=True)
        over = time.time() - START > BUDGET or (name == os.environ.get("STOP_RUN") and k == int(os.environ["STOP_AT"]))
        if k < N and (over or time.time() - tc > CHUNK): save(ck, k=k, u=u, q=q, t=np.array(t), U=np.array(U), p=np.array(p), torque=np.array(tq), dt=dt); tc = time.time()
        if k < N and over: print(name, "paused at step", k, flush=True); sys.exit(3)
    s = D.steady(u, q); chg = float(np.abs(U[-1] - U[-2]).max())
    save("pict/%s.npz" % name, t=np.array(t), U=np.array(U), p=np.array(p), U_end=u, p_end=q, torque=np.array(tq), dt=dt, n=n, last_change=chg)
    if os.path.exists(ck): os.remove(ck)
    print("DONE %-26s dt %.1e T %.2f  u l2 %.3e max %.3e ur %.1e p l2 %.3e  torque in %.3f out %.3f (exact %.3f)  last change %.1e  %.0f s" % (name, dt, T, s["u_l2"], s["u_max"], s["ur_max"], s["p_l2"], s["torque_inner"], s["torque_outer"], E.TORQUE, chg, time.time() - t0), flush=True)
if __name__ == "__main__": # several runs in one job: separate them with "--"; finished runs (npz present) are skipped
    for job in " ".join(sys.argv[1:]).split(" -- "):
        a = job.split(); kw = {}
        if os.path.exists("pict/%s.npz" % a[0]): continue
        for x in a[5:]: k, v = x.split("="); kw[{"ring": "ring_"}.get(k, k)] = v if k == "init" else (int(v) if k in ("ring", "every", "c") else float(v))
        run(a[0], int(a[1]), a[2], float(a[3]), float(a[4]), **kw); torch.cuda.empty_cache()
