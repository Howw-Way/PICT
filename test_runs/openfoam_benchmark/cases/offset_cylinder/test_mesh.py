"""PICT mesh tests: every block connection against the OpenFOAM face connectivity, free stream, gradients of a linear and a quadratic field."""
import oc, pc, numpy as np, torch, PISOtorch
import ofbench as B
m = oc.Mesh("of/tutorial"); c = m.c; f = pc.flow(m, 0.0025, nu=0.1); dom = f.dom; nI = m.nI
print("orientation", dom.GetCoordinateOrientation(), " connections", len(f.con), " boundary flux balance", B.to_np(dom.GetBoundaryFluxBalance()))
ts = torch.tensor([0.0025], dtype=torch.float64); PISOtorch.SetupAdvectionMatrix(dom, ts, 0); row, ind = B.to_np(dom.C.row), B.to_np(dom.C.index)
P = {(i, j) for i in range(c.n_cells) for j in ind[row[i]:row[i+1]] if j != i}; O = {(a, b) for a, b in zip(c.owner[:nI], c.neighbour)}; O |= {(b, a) for a, b in O}
print("neighbour pairs PICT %d OpenFOAM %d, only in one of them: %d" % (len(P), len(O), len(P ^ O)))
blk = np.zeros(c.n_cells, int)
for k, i in enumerate(m.idx): blk[i] = k
print("pairs across blocks: %d; blocks connected %d" % (sum(blk[a] != blk[b] for a, b in O)/2, len({tuple(sorted((blk[a], blk[b]))) for a, b in O if blk[a] != blk[b]})))
C, bC = c.centres, c.face_centres[m.bf]
def setU(u):
    for b, v in zip(f.bl, f.split(pc.T(u), 2)): b.setVelocity(v)
    dom.UpdateDomainData(); f.dom.UpdateDomainData()
def pgrad(u): setU(u); g = PISOtorch.ComputeSpatialVelocityGradients(dom); return np.stack([m.gather([B.to_np(g[k][i][0]) for k in range(20)]) for i in (0, 1)], 1)
inner = np.ones(c.n_cells, bool); inner[m.bo] = False
for name, u, ex in (("linear", np.stack([2*C[:, 0] - 3*C[:, 1], C[:, 1]], 1), lambda X: np.array([[2., -3.], [0., 1.]])[None]), ("quadratic", np.stack([C[:, 0]**2, C[:, 0]*C[:, 1]], 1), lambda X: np.stack([np.stack([2*X[:, 0], 0*X[:, 0]], 1), np.stack([X[:, 1], X[:, 0]], 1)], 1))):
    e = np.abs(pgrad(u) - ex(C)).max((1, 2)); ub = np.stack([2*bC[:, 0] - 3*bC[:, 1], bC[:, 1]], 1) if name == "linear" else np.stack([bC[:, 0]**2, bC[:, 0]*bC[:, 1]], 1)
    eg = np.abs(np.stack([m.grad(u[:, i], ub[:, i]) for i in (0, 1)], 1) - ex(C)).max((1, 2))
    print("%-9s gradient, cells without boundary faces: PICT finite differences max %.3f rms %.3f | Green-Gauss max %.3f rms %.3f ; boundary cells Green-Gauss max %.3f" % (name, e[inner].max(), np.sqrt((e[inner]**2).mean()), eg[inner].max(), np.sqrt((eg[inner]**2).mean()), eg[~inner].max()))
# free stream: divergence of a uniform velocity (interior cells) by PICT's own operator, relative to the cell size
for v in ((1, 0), (0, 1)):
    setU(np.tile(np.array(v, float), (c.n_cells, 1))); d = PISOtorch.ComputeVelocityDivergence(dom); d = np.concatenate([B.to_np(x).ravel() for x in d]) if isinstance(d, (list, tuple)) else B.to_np(d).ravel(); h = np.sqrt(c.volumes/m.depth)
    k = np.argmax(np.abs(d/h)*inner); print("uniform velocity %s: net flux out of interior cells / cell size: max %.3e at (%.2f, %.2f), rms %.3e" % (v, np.abs(d/h)[inner].max(), C[k, 0], C[k, 1], np.sqrt(((d/h)[inner]**2).mean())))
