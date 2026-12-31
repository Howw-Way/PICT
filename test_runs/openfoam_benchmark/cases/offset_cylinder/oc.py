"""Shared pieces of the offset-cylinder case: mesh/block handling, viscosity model, Green-Gauss operators, PICT setup, force integration."""
import sys, os, re, shutil, numpy as np
sys.path.insert(0, "../../lib"); import ofbench as B
HERE = os.path.dirname(os.path.abspath(__file__)); TUT = B.TUTORIALS + "/incompressible/nonNewtonianIcoFoam/offsetCylinder"
SIZES = [(10, 10)]*13 + [(10, 5)]*2 + [(10, 10)]*3 + [(10, 5)]*2      # nx, ny of the 20 blocks in blockMeshDict order
NU0, NUINF, M, N = 0.01, 10.0, 0.4, 3.0                                # CrossPowerLaw coefficients of the tutorial
WALLS = ("down", "up", "cylinder")

def cross(sr): return NUINF + (NU0 - NUINF)/(1 + (M*sr)**N)

# ------------------------------------------------------------------ OpenFOAM cases
def sub(path, *rep):
    t = open(path).read()
    for a, b in rep:
        t, n = re.subn(a, b, t); assert n >= 1, (path, a)
    open(path, "w").write(t)

def make_case(name, dt=0.0025, end=2.0, write_steps=1, refine=1, newtonian=None, tight=False, model=None):
    """Copy of the tutorial. With the default arguments only output settings differ from it; everything else is an extension."""
    d = os.path.join(HERE, "of", name)
    if os.path.exists(d): shutil.rmtree(d)
    os.makedirs(os.path.dirname(d), exist_ok=True); shutil.copytree(TUT, d)
    sub(d + "/system/controlDict", (r"writeControl\s+\w+;", "writeControl    timeStep;"), (r"writeInterval\s+[\d.]+;", "writeInterval   %d;" % write_steps),
        (r"writePrecision\s+\d+;", "writePrecision  12;"), (r"timePrecision\s+\d+;", "timePrecision   9;"))
    if (dt, end) != (0.0025, 2.0): sub(d + "/system/controlDict", (r"deltaT\s+[\d.]+;", "deltaT          %.10g;" % dt), (r"endTime\s+[\d.]+;", "endTime         %g;" % end))
    if refine != 1: sub(d + "/system/blockMeshDict", (r"\((10) (10|5) 1\) simple", lambda m: "(%d %d 1) simple" % (int(m.group(1))*refine, int(m.group(2))*refine)))
    if newtonian: sub(d + "/constant/transportProperties", (r"transportModel\s+CrossPowerLaw;", "transportModel  Newtonian;\nnu              %g;" % newtonian))
    if tight: sub(d + "/system/fvSolution", (r"tolerance\s+1e-6;", "tolerance       1e-11;"), (r"relTol\s+0.1;", "relTol          0.001;"), (r"tolerance\s+1e-05;", "tolerance       1e-12;"))
    return d

def solve(d):
    B.of_run("blockMesh", d); B.of_run("nonNewtonianIcoFoam", d)

def collect(d, out, keep_mesh=True, fields=("U", "p", "nu")):
    """All written times -> npz (U [nt,nc,2], p, nu, wall/outlet face values, face fluxes), then the time directories (except 0) are deleted."""
    c = B.Case(d); T = c.times(); r = {k: [] for k in fields}; t = []; phi = []; Uo = []
    for tt, n in T:
        if tt == 0: continue
        t.append(tt); r["U"].append(c.field(n, "U")[:, :2]); r["p"].append(c.field(n, "p"))
        if "nu" in fields: r["nu"].append(c.field(n, "nu"))
        phi.append(read_phi(c, n))
        shutil.rmtree(os.path.join(d, n))
    np.savez_compressed(out, t=np.array(t), phi=np.array(phi), **{k: np.array(v) for k, v in r.items()})
    print("wrote", out, len(t), "times", flush=True)

def read_phi(c, n):
    """Face fluxes [n_faces]: internal faces followed by the patches."""
    t = B._body(B._read(os.path.join(c.path, n, "phi"))); i = t.index("internalField"); j = t.index("boundaryField")
    m = re.search(r"List<scalar>\s*(\d+)\s*\(", t[i:j]); a = t[i + m.end():j]; phi = np.zeros(len(c.faces)); nI = len(c.neighbour)
    phi[:nI] = np.array(a[:a.index(")")].split(), float)
    for p, (s, k) in c.patches.items():
        m = re.search(r"\b%s\s*\{" % p, t[j:]); b = t[j + m.end():]; b = b[:b.index("}")]
        if "value" in b:
            q = b[b.index("value"):]; mm = re.search(r"List<scalar>\s*(\d+)\s*\(", q)
            if mm: q = q[mm.end():]; phi[s:s + k] = np.array(q[:q.index(")")].split(), float)
            else: phi[s:s + k] = float(re.search(r"uniform\s+([-\d.e+]+)", q).group(1))
    return phi

# ------------------------------------------------------------------ mesh
class Mesh:
    """OpenFOAM mesh of the case split in its 20 blocks; Green-Gauss operators as in OpenFOAM (gaussGrad, linear) as scipy matrices."""
    def __init__(self, d, refine=1):
        from scipy.sparse import csr_matrix
        self.c = c = B.Case(d); self.idx = B.block_cells([(a*refine, b*refine) for a, b in SIZES]); assert sum(i.size for i in self.idx) == c.n_cells
        self.grids = [B.grid_from_cells(c, i) for i in self.idx]
        self.nI = nI = len(c.neighbour); self.depth = np.ptp(c.points[:, 2]); o, n = c.owner, c.neighbour; S = c.face_areas; C = c.centres; F = c.face_centres
        d0 = np.abs(np.einsum("ij,ij->i", S[:nI], F[:nI] - C[o[:nI]])); d1 = np.abs(np.einsum("ij,ij->i", S[:nI], C[n] - F[:nI])); w = d1/(d0 + d1); self.w = w
        self.bf = np.concatenate([np.arange(s, s + k) for p, (s, k) in c.patches.items() if p != "defaultFaces"]) # boundary faces in the order left,right,down,up,cylinder
        self.patch = {}; k0 = 0
        for p, (s, k) in c.patches.items():
            if p != "defaultFaces": self.patch[p] = np.arange(k0, k0 + k); k0 += k
        self.bo = o[self.bf]; self.bS = S[self.bf][:, :2]; self.bA = np.linalg.norm(self.bS, axis=1); self.bn = self.bS/self.bA[:, None]
        d = F[self.bf] - C[self.bo]; self.bdc = 1/np.einsum("ij,ij->i", d[:, :2], self.bn) # patch deltaCoeffs with the wall-normal distance
        V = c.volumes; self.V = V; ar = np.arange(nI); nb = len(self.bf); self.nb = nb
        self.G, self.Gb = [], [] # gradient component j = G[j] @ cell values + Gb[j] @ boundary face values
        for j in (0, 1):
            s = S[:nI, j]; r = np.concatenate([o[:nI], o[:nI], n, n]); q = np.concatenate([o[:nI], n, o[:nI], n]); v = np.concatenate([s*w, s*(1 - w), -s*w, -s*(1 - w)])
            self.G.append(csr_matrix((v/V[r], (r, q)), shape=(c.n_cells,)*2)); self.Gb.append(csr_matrix((self.bS[:, j]/V[self.bo], (self.bo, np.arange(nb))), shape=(c.n_cells, nb)))
    # numpy versions, used for the analysis of both solvers
    def grad(self, q, qb): return np.stack([self.G[j] @ q + self.Gb[j] @ qb for j in (0, 1)], 1) # [nc,2]
    def bvel(self, U, outlet=None):
        """Boundary face velocities: inlet (1,0), walls 0, outlet = cell value (zeroGradient) or the given values."""
        b = np.zeros((self.nb, 2)); b[self.patch["left"], 0] = 1; r = self.patch["right"]; b[r] = U[self.bo[r]] if outlet is None else outlet; return b
    def gradU(self, U, Ub):
        """g[:, i, j] = d u_i / d x_j in cells and on the boundary faces (OpenFOAM: cell gradient with its normal component replaced by snGrad)."""
        g = np.stack([self.grad(U[:, i], Ub[:, i]) for i in (0, 1)], 1); gb = g[self.bo]; sn = (Ub - U[self.bo])*self.bdc[:, None]
        gb = gb + (sn - np.einsum("fij,fj->fi", gb, self.bn))[:, :, None]*self.bn[:, None, :]; return g, gb
    def strain(self, g): s = 0.5*(g + g.transpose(0, 2, 1)); return np.sqrt(2*(s**2).sum((1, 2)))
    def forces(self, U, p, Ub, nu_of, patch="cylinder", extrapolate=False):
        """Force (per unit depth and density) of the fluid on a wall patch: pressure part and viscous part. nu_of(strain rate) -> viscosity at the wall faces.
        Wall pressure = cell value (OpenFOAM's zeroGradient) or linearly extrapolated with the Green-Gauss pressure gradient."""
        f = self.patch[patch]; g, gb = self.gradU(U, Ub); gb = gb[f]; pw = p[self.bo[f]].copy()
        if extrapolate:
            pb = p[self.bo]; gp = self.grad(p, pb); pw = pw + np.einsum("fj,fj->f", gp[self.bo[f]], self.c.face_centres[self.bf[f]][:, :2] - self.c.centres[self.bo[f]][:, :2])
        nuw = nu_of(self.strain(gb)); S = self.bS[f]/self.depth
        Fp = (pw[:, None]*S).sum(0); Fv = -(nuw[:, None]*np.einsum("fij,fj->fi", gb + gb.transpose(0, 2, 1), S)).sum(0); return Fp, Fv
    def section_flux(self, U, x):
        """Volume flux through the vertical grid line at x (only for x where faces are aligned with x = const): linear face interpolation of U."""
        c = self.c; nI = self.nI; f = np.nonzero((np.abs(c.face_centres[:nI, 0] - x) < 1e-6) & (np.abs(c.face_areas[:nI, 1]) < 1e-9))[0]
        s = np.abs(c.face_areas[f, 0])/self.depth; u = self.w[f]*U[c.owner[f], 0] + (1 - self.w[f])*U[c.neighbour[f], 0]; return (s*u).sum(), s.sum()

    # block <-> OpenFOAM ordering
    def gather(self, blocks): # list of [k,ny,nx] or [ny,nx] -> [nc,k] or [nc]
        a = blocks[0]; q = np.zeros((self.c.n_cells,) + (() if a.ndim == 2 else (a.shape[0],)))
        for i, b in zip(self.idx, blocks): q[i] = b if b.ndim == 2 else np.moveaxis(b, 0, -1)
        return q

SIDES = ("-x", "+x", "-y", "+y")
def edge(g, s): # vertices [n,2] along a block side, in the direction of increasing remaining axis
    g = g[0]; e = {"-x": g[:, :, 0], "+x": g[:, :, -1], "-y": g[:, 0, :], "+y": g[:, -1, :]}[s]; return e.T

def connections(grids):
    """Finds all block connections and the boundary sides from the vertex coordinates: [(block, side, other, side, same direction)], {(block, side): patch name}"""
    con, bnd = [], {}
    E = {(b, s): edge(g, s) for b, g in enumerate(grids) for s in SIDES}; done = set()
    for a in E:
        if a in done: continue
        for b in E:
            if b == a or len(E[b]) != len(E[a]): continue
            same, rev = np.abs(E[a] - E[b]).max() < 1e-6, np.abs(E[a] - E[b][::-1]).max() < 1e-6
            if same or rev: con.append((a[0], a[1], b[0], b[1], bool(same))); done |= {a, b}; break
        else:
            m = E[a].mean(0); x, y = E[a][:, 0], E[a][:, 1]
            bnd[a] = "left" if np.ptp(x) < 1e-6 and x[0] < -4.9 else "right" if np.ptp(x) < 1e-6 and x[0] > 4.9 else "down" if np.ptp(y) < 1e-6 and y[0] < -1.49 else \
                "up" if np.ptp(y) < 1e-6 and y[0] > 2.49 else "cylinder"
            if bnd[a] == "cylinder": assert np.abs(np.hypot(x, y) - 1).max() < 1e-5, a
    return con, bnd
