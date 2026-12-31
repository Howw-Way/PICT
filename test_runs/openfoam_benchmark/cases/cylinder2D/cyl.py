"""Mesh mapping, forces and helpers shared by run_pict.py / analyze.py / render.py (cylinder2D)."""
import os, sys, numpy as np
sys.path.insert(0, "../../lib"); import ofbench as B
U0, D, NU, DT, LZ = 0.012984, 0.12, 1.558e-5, 0.05, 0.015; T0 = D/U0
SIZES = [(16, 15), (16, 15), (61, 15), (61, 61), (15, 61), (16, 15), (16, 15), (61, 15), (61, 61), (15, 61), (69, 15), (69, 61), (1, 15), (1, 61)]
NAMES = ["BL", "ML", "TL", "Oleft", "Otop", "Oright", "Obot", "TC", "BC", "BR", "MR", "TR"]

def index_blocks():
    """Logical cell index arrays [ny,nx] of the 12 PICT blocks, x and y (rows) increasing in +x, +y direction except for the O-grid blocks, where the
    second direction is radial. Upper half: blockMesh blocks, lower half: cell k + n_half is the mirror image of cell k (mirrorMesh appends the mirrored cells)."""
    b = B.block_cells(SIZES); nh = sum(x*y for x, y in SIZES); lo = lambda a: a[::-1] + nh # mirrored, y increasing
    ml, mr = np.concatenate([b[12], b[7]], 1), np.concatenate([b[2], b[10]], 1) # rows next to the centre line
    tl, tc, tr = np.concatenate([b[13], b[8]], 1), np.concatenate([b[9], b[4]], 1), np.concatenate([b[3], b[11]], 1)
    # O-grid: b1 (0..45 deg, x = radial out), b0 (45..90, x radial out, y towards 90), b5 (135..90, x radial in, y towards 90), b6 (180..135, x radial in)
    top = np.concatenate([b[5][:, ::-1].T, b[0].T[:, ::-1]], 1)              # x: 135 -> 45 deg, y: radial out
    right = np.concatenate([lo(b[1]), b[1]], 0)                              # x: radial out, y: -45 -> 45 deg
    left = np.concatenate([lo(b[6]), b[6]], 0)                               # x: radial in, y: 225 -> 135 deg
    return dict(BL=lo(tl), ML=np.concatenate([lo(ml), ml], 0), TL=tl, Oleft=left, Otop=top, Oright=right, Obot=top[::-1] + nh, TC=tc, BC=lo(tc), BR=lo(tr), MR=np.concatenate([lo(mr), mr], 0), TR=tr)

# (block, side, block, side, axis): "-y" = remaining axes run in the same direction, "+y"/"+x" = inverted
CONN = [("BL", "+y", "ML", "-y", "-x"), ("ML", "+y", "TL", "-y", "-x"), ("BR", "+y", "MR", "-y", "-x"), ("MR", "+y", "TR", "-y", "-x"),
        ("BL", "+x", "BC", "-x", "-y"), ("BC", "+x", "BR", "-x", "-y"), ("TL", "+x", "TC", "-x", "-y"), ("TC", "+x", "TR", "-x", "-y"),
        ("ML", "+x", "Oleft", "-x", "-y"), ("Oright", "+x", "MR", "-x", "-y"), ("Otop", "+y", "TC", "-y", "-x"), ("BC", "+y", "Obot", "-y", "-x"),
        ("Oright", "+y", "Otop", "+x", "-y"), ("Oright", "-y", "Obot", "+x", "+y"), ("Oleft", "+y", "Otop", "-x", "+y"), ("Oleft", "-y", "Obot", "-x", "-y")]
INLET = [("BL", "-x"), ("ML", "-x"), ("TL", "-x")]; OUTLET = [("BR", "+x"), ("MR", "+x"), ("TR", "+x")]
SLIP = [("BL", "-y"), ("BC", "-y"), ("BR", "-y"), ("TL", "+y"), ("TC", "+y"), ("TR", "+y")]
WALL = [("Oleft", "+x"), ("Otop", "-y"), ("Oright", "-x"), ("Obot", "+y")]

def side_line(a, side):
    """values [..., ny, nx] on a side of a block"""
    return {"-x": a[..., 0], "+x": a[..., -1], "-y": a[..., 0, :], "+y": a[..., -1, :]}[side]

def grids(case, cache="grids.npz"):
    """vertex grids of all blocks (cached) + checks: unique cover of all cells, matching vertices across every connection, right-handed blocks, cell centres"""
    idx = index_blocks(); assert np.array_equal(np.sort(np.concatenate([i.ravel() for i in idx.values()])), np.arange(case.n_cells))
    if os.path.exists(cache): z = np.load(cache); g = {n: z[n] for n in NAMES}
    else: g = {n: B.grid_from_cells(case, idx[n]) for n in NAMES}; np.savez(cache, **g)
    dev = 0
    for n in NAMES:
        v = g[n][0]; c = 0.25*(v[:, 1:, 1:] + v[:, 1:, :-1] + v[:, :-1, 1:] + v[:, :-1, :-1]); a, b = v[:, 1:, 1:] - v[:, :-1, :-1], v[:, 1:, :-1] - v[:, :-1, 1:]
        A = 0.5*(a[0]*b[1] - a[1]*b[0]); assert (A > 0).all(), ("left-handed", n); assert np.allclose(A*LZ, case.volumes[idx[n]], rtol=1e-6), n
        dev = max(dev, np.abs(c - np.moveaxis(case.centres[idx[n]][..., :2], -1, 0)).max())
    for a, sa, b, sb, ax in CONN:
        p, q = side_line(g[a][0], sa), side_line(g[b][0], sb); q = q if ax[0] == "-" else q[:, ::-1]
        assert np.abs(p - q).max() < 1e-12, (a, sa, b, sb, np.abs(p - q).max())
    # every cell pair that touches across a connection must be an internal face of the OpenFOAM mesh
    nb = set(zip(case.owner[:len(case.neighbour)].tolist(), case.neighbour.tolist()))
    for a, sa, b, sb, ax in CONN:
        p, q = side_line(idx[a], sa), side_line(idx[b], sb); q = q if ax[0] == "-" else q[::-1]
        assert all((min(i, j), max(i, j)) in nb for i, j in zip(p.tolist(), q.tolist())), (a, b)
    return idx, g, dev

def bc_faces(case):
    """velocity boundary values for Green-Gauss (the outlet and the slip walls: zeroGradient / tangential)"""
    return {"inlet": np.array([U0, 0, 0]), "cylinder": np.zeros(3)}

class Forces:
    """Force coefficients on the cylinder from cell fields: same formula for both solvers. p_wall = p_cell (as OpenFOAM's zeroGradient) or, extrapolate=True,
    linear extrapolation from the two wall-nearest cells; viscous stress nu*dev(grad U + grad U^T) with the wall-normal part of grad U from the wall cell value."""
    def __init__(self, case, idx):
        f = case.patch_faces("cylinder"); self.o = f["owner"]; A = np.linalg.norm(f["areas"], axis=1); self.S = f["areas"]; self.A = A; self.n = f["areas"]/A[:, None]
        d = f["centres"] - case.centres[self.o]; self.dn = np.einsum("ij,ij->i", d, self.n); self.c = case
        second = {}
        for b, s in WALL:
            i = idx[b]; m = {"-x": (i[:, 0], i[:, 1]), "+x": (i[:, -1], i[:, -2]), "-y": (i[0], i[1]), "+y": (i[-1], i[-2])}[s]; second.update(zip(m[0].tolist(), m[1].tolist()))
        self.o2 = np.array([second[k] for k in self.o.tolist()]); self.d2 = np.linalg.norm(case.centres[self.o2] - case.centres[self.o], axis=1); self.d1 = np.linalg.norm(d, axis=1)
        self.q = 0.5*U0**2*D*LZ
        # Green-Gauss stencil of the wall cells only
        nI = len(case.neighbour); w = {}; sel = set(self.o.tolist())
        self.faces = [k for k in range(len(case.owner)) if case.owner[k] in sel or (k < nI and case.neighbour[k] in sel)]
        k = np.array(self.faces); inn = k < nI; o, n = case.owner[k], np.where(inn, case.neighbour[np.minimum(k, nI - 1)], 0); Sf = case.face_areas[k]
        a = np.abs(np.einsum("ij,ij->i", Sf, case.face_centres[k] - case.centres[o])); b = np.abs(np.einsum("ij,ij->i", Sf, case.centres[n] - case.face_centres[k]))
        self.gg = (k, inn, o, n, Sf, np.where(inn, b/(a + b), 1.0)); self.pos = {c: i for i, c in enumerate(self.o.tolist())}
        s0, m0 = case.patches["cylinder"]; self.wallf = (k >= s0) & (k < s0 + m0)
    def __call__(self, U, p, extrapolate=False, split=False):
        if U.shape[1] == 2: U = np.concatenate([U, np.zeros((len(U), 1))], 1)
        k, inn, o, n, Sf, w = self.gg; Uf = w[:, None]*U[o] + (1 - w)[:, None]*U[n]; Uf[self.wallf] = 0
        G = np.zeros((len(self.o), 3, 3)); T = Sf[:, :, None]*Uf[:, None, :] # d_i U_j
        for j in range(len(k)):
            i = self.pos.get(int(o[j]));
            if i is not None: G[i] += T[j]
            if inn[j]:
                i = self.pos.get(int(n[j]))
                if i is not None: G[i] -= T[j]
        G /= self.c.volumes[self.o][:, None, None]
        sn = (0 - U[self.o])/self.dn[:, None]; G += self.n[:, :, None]*(sn - np.einsum("ij,ijk->ik", self.n, G))[:, None, :]
        s = G + np.moveaxis(G, 1, 2); s -= np.trace(s, axis1=1, axis2=2)[:, None, None]/3*np.eye(3)
        pw = p[self.o] + ((p[self.o] - p[self.o2])/self.d2*self.d1 if extrapolate else 0)
        fp = (self.S*pw[:, None]).sum(0)/self.q; fv = -NU*np.einsum("ij,ijk->k", self.S, s)/self.q
        return (fp[:2], fv[:2]) if split else fp[:2] + fv[:2]

def force_weights(case, idx, cache="force_weights.npz"):
    """Forces is linear in the fields: weights wU [2 (Cd, Cl viscous), 2 components, n_cells] and wp [4 (Cd, Cl pressure; the same with extrapolated wall pressure), n_cells]"""
    if os.path.exists(cache): z = np.load(cache); return z["wU"], z["wp"]
    f = Forces(case, idx); k, inn, o, n, _, _ = f.gg; cells = np.unique(np.concatenate([o, n[inn], f.o, f.o2])); wU = np.zeros((2, 2, case.n_cells)); wp = np.zeros((4, case.n_cells))
    z = np.zeros(case.n_cells); Z = np.zeros((case.n_cells, 2))
    for c in cells:
        for j in (0, 1): Z[c, j] = 1; wU[:, j, c] = f(Z, z); Z[c, j] = 0
        z[c] = 1; wp[:2, c] = f(Z, z); wp[2:, c] = f(Z, z, extrapolate=True); z[c] = 0
    np.savez(cache, wU=wU, wp=wp); return wU, wp

def perturbation(centres, amp=0.05, x0=1.5*D, s=0.5*D):
    """common asymmetric start perturbation of the extension: velocity of the stream function A exp(-r^2/(2 s^2)) around (x0, 0) (even in y, so it breaks the
    mirror symmetry), largest velocity amp*U0. [n_cells,2]"""
    x, y = centres[:, 0] - x0, centres[:, 1]; e = np.exp(-(x*x + y*y)/(2*s*s)); A = amp*U0*s*np.exp(0.5); return np.stack([-A*y/s**2*e, A*x/s**2*e], 1)
