"""PICT on the meshes, time steps and initial states of the five icoFoam cavity tutorials."""
import sys, os, numpy as np
sys.path.insert(0, "../../lib"); import torch, ofbench as B
os.makedirs("pict", exist_ok=True)
MODE = sys.argv[1] # stock | predictor
PTOL = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-10
TAG = "_" + MODE + (sys.argv[3] if len(sys.argv) > 3 else "")
CASES = {"cavity": (0.01, 0.005, 0.0, 0.5), "cavityFine": (0.01, 0.0025, 0.5, 0.7), "cavityGrade": (0.01, 0.0025, 0.5, 0.7), "cavityHighRe": (0.001, 0.005, 0.5, 2.0), "cavityClipped": (0.01, 0.005, 0.5, 0.6)}
def setup(name):
    c = B.Case("of/tutorial/" + name)
    if name == "cavity" or name == "cavityHighRe": idx = [B.block_cells([(20, 20)])[0]]
    elif name == "cavityFine": idx = [B.block_cells([(41, 41)])[0]]
    elif name == "cavityGrade":
        b = B.block_cells([(10, 10)]*4); idx = [np.block([[b[0], b[1]], [b[2], b[3]]])]
    else: # clipped: block 0 lower left, 1 above it, 2 upper right
        b = B.block_cells([(12, 8), (12, 12), (8, 12)]); idx = [np.concatenate([b[0], b[1]], 0), b[2]]
    return c, idx, [B.grid_from_cells(c, i) for i in idx]
for name, (nu, dt, t0, t1) in CASES.items():
    c, idx, grids = setup(name); lid = torch.tensor([[1.0, 0.0]], dtype=torch.float64, device="cuda")
    if name == "cavityHighRe": # continues from the final state of the Re=10 run of the same solver, as in the tutorial
        U0 = [last_cavity]
    else: U = c.field(t0, "U"); U0 = [np.moveaxis(U[i][..., :2], -1, 0) for i in idx]
    if name == "cavityClipped": # the upper right block is connected to the upper 12 rows of a single left block -> split the left block
        b = B.block_cells([(12, 8), (12, 12), (8, 12)]); idx = b; grids = [B.grid_from_cells(c, i) for i in idx]; U0 = [np.moveaxis(U[i][..., :2], -1, 0) for i in idx]
    dom = B.pict_domain(grids, nu, velocities=U0); bl = dom.getBlocks()
    for b in bl: b.CloseAllBoundaries()
    if name == "cavityClipped":
        bl[0].ConnectBlock("+y", bl[1], "-y", "-x"); bl[1].ConnectBlock("+x", bl[2], "-x", "-y"); bl[1].CloseBoundary("+y", lid); bl[2].CloseBoundary("+y", lid)
    else: bl[0].CloseBoundary("+y", lid)
    dom.PrepareSolve()
    sim = B.pict_sim(dom, dt, prep_fn=B.add_pressure_predictor() if MODE == 'predictor' else None, non_orthogonal=False, pressure_tol=PTOL)
    n = int(round((t1 - t0)/dt)); U = np.zeros((n + 1, c.n_cells, 2)); p = np.zeros((n + 1, c.n_cells)); t = t0 + dt*np.arange(n + 1)
    def rec(k):
        for b, i in zip(bl, idx): U[k][i] = np.moveaxis(B.to_np(b.velocity)[0], 0, -1); p[k][i] = B.to_np(b.pressure)[0, 0]
    rec(0)
    for k in range(1, n + 1): B.advance(sim, 1); rec(k)
    if name == "cavity": last_cavity = np.moveaxis(U[-1][idx[0]], -1, 0)
    np.savez_compressed("pict/%s%s.npz" % (name, TAG), t=t, U=U, p=p)
    of = c.field(t1, "U")[:, :2]; e = B.errors(U[-1].T, of.T, c.volumes, scale=1.0); po = c.field(t1, "p"); po = po - np.average(po, weights=c.volumes); pp = p[-1] - np.average(p[-1], weights=c.volumes)
    print("%-14s steps %4d  dU l2 %.2e linf %.2e (rel. to lid)   p: of rms %.3e pict rms %.3e ratio %.4f" % (name, n, e["l2"], e["linf"], po.std(), pp.std(), (pp*po).sum()/(po*po).sum()), flush=True)
