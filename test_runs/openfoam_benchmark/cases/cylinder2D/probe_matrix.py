"""where the pressure matrix is not symmetric / has non-zero row or column sums, per block and block connection. Saves probe_matrix.npz"""
import signal; signal.alarm(300)
import collections, torch, numpy as np, run_pict as R, cyl as C, scipy.sparse as sp
r = R.Run("stock", ptol=1e-6); R.B.advance(r.sim, 3); cap = {}
def grab(domain, **kw):
    if "b" not in cap: cap["P"] = domain.P.clone(); cap["b"] = domain.pressureRHSdiv.clone(); cap["A"] = domain.A.clone()
fn = dict(r.sim.prep_fn); R.S.append_prep_fn(fn, "POST_PRESSURE_SETUP", grab); r.sim.prep_fn = fn; R.B.advance(r.sim, 1); P = cap["P"]
A = sp.csr_matrix((P.value.cpu().numpy(), P.index.cpu().numpy(), P.row.cpu().numpy()), shape=[P.getRows()]*2); n = A.shape[0]
names, blk, J, I, NY, NX = C.NAMES, [], [], [], [], []
for k, m in enumerate(names): s = r.idx[m].shape; j, i = np.indices(s); blk.append(np.full(j.size, k)); J.append(j.ravel()); I.append(i.ravel()); NY.append(np.full(j.size, s[0])); NX.append(np.full(j.size, s[1]))
blk, J, I, NY, NX = map(np.concatenate, (blk, J, I, NY, NX)); xy = np.load("mesh.npz")["centres"][r.perm, :2]/C.D; rs, cs = np.asarray(A.sum(1)).ravel(), np.asarray(A.sum(0)).ravel(); diag = A.diagonal()
np.savez("probe_matrix.npz", data=A.data, indices=A.indices, indptr=A.indptr, b=cap["b"].cpu().numpy(), diagA=cap["A"].cpu().numpy(), blk=blk, J=J, I=I, xy=xy)
print("nnz per row", collections.Counter(np.diff(A.indptr).tolist())); d = (A - A.T).tocoo(); m = (d.row < d.col); e = np.abs(d.data[m])/np.abs(diag[d.row[m]]); br, bc = blk[d.row[m]], blk[d.col[m]]
print("relative asymmetry |a_ij - a_ji|/|a_ii| by block pair (max, mean, count > 1e-10)")
for a, c in sorted(set(zip(br.tolist(), bc.tolist()))): q = (br == a) & (bc == c); print("  %-6s %-6s max %.1e mean %.1e  n %d" % (names[a], names[c], e[q].max(), e[q].mean(), (e[q] > 1e-10).sum()))
for t, v in (("row", rs), ("column", cs)):
    q = np.abs(v/diag); print(t, "sums / diag > 1e-10: %d cells, max %.2e" % ((q > 1e-10).sum(), q.max()))
    for k, nm in enumerate(names):
        w = (blk == k) & (q > 1e-10)
        if w.any(): z = np.nonzero(w)[0]; o = z[np.argsort(-q[z])][:4]; print("  %-6s n %4d of %5d max %.1e  on edges x0 %d x1 %d y0 %d y1 %d interior %d | " % (nm, w.sum(), (blk == k).sum(), q[w].max(), (w & (I == 0)).sum(), (w & (I == NX - 1)).sum(), (w & (J == 0)).sum(), (w & (J == NY - 1)).sum(), (w & (I > 0) & (J > 0) & (I < NX - 1) & (J < NY - 1)).sum()), [(int(J[x]), int(I[x]), "%.1e" % (v[x]/diag[x])) for x in o])
