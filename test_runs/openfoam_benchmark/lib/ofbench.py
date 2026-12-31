"""Shared tools of the PICT vs. OpenFOAM-tutorial benchmark.

OpenFOAM side: Case reads an ASCII OpenFOAM case (mesh + fields), numpy only.
PICT side: grids are built from the OpenFOAM mesh itself (grid_from_cells), so cell [j,i] of a PICT block IS OpenFOAM cell idx[j,i]
and fields are compared cell by cell without interpolation.
Imports of torch / PISOtorch are inside the PICT functions, so analysis and rendering scripts do not need the GPU (run them with NOGPU=1)."""
import os, re, subprocess, json
import numpy as np

LIB = os.path.dirname(os.path.abspath(__file__))
OFENV = os.path.join(LIB, "ofenv.sh")
TUTORIALS = os.path.join(os.environ.get("OPENFOAM_ENV", "/home/howw/anaconda3/envs/openfoam"), "tutorials")

# ---------------------------------------------------------------- OpenFOAM

def of_run(cmd, cwd, log=None):
    """Run an OpenFOAM command (list or string) in case directory cwd, output goes to <cwd>/<log>. Raises on failure."""
    if isinstance(cmd, str): cmd = cmd.split()
    log = os.path.join(cwd, log or "log." + os.path.basename(cmd[0]))
    with open(log, "w") as f:
        r = subprocess.run([OFENV] + cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError("%s failed, see %s:\n%s" % (cmd, log, open(log).read()[-1500:]))
    return log

def of_set(case, file, **entries):
    """foamDictionary -set for each entry, e.g. of_set(case, "system/controlDict", writeInterval=5, writePrecision=12)"""
    for k, v in entries.items():
        subprocess.run([OFENV, "foamDictionary", file, "-entry", k, "-set", str(v)], cwd=case, check=True, stdout=subprocess.DEVNULL)

def _strip(txt):
    txt = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
    return re.sub(r"//[^\n]*", "", txt)

def _read(path):
    with open(path, "rb") as f: raw = f.read()
    head = raw[:1200].decode("latin1")
    if re.search(r"format\s+binary", head): raise ValueError("%s is binary, set writeFormat ascii" % path)
    return _strip(raw.decode("latin1"))

def _body(txt): # after the FoamFile header
    i = txt.find("FoamFile")
    return txt[txt.index("}", i) + 1:] if i >= 0 else txt

class Case:
    """OpenFOAM case directory. Attributes: points [nP,3], faces (list of index arrays), owner, neighbour, patches {name: (start, n)}."""
    def __init__(self, path, region_mesh="constant/polyMesh"):
        self.path = path; m = os.path.join(path, region_mesh)
        t = _body(_read(os.path.join(m, "points"))); t = t[t.index("(") + 1:t.rindex(")")]
        self.points = np.array(t.replace("(", " ").replace(")", " ").split(), dtype=np.float64).reshape(-1, 3)
        t = _body(_read(os.path.join(m, "faces"))); t = t[t.index("(") + 1:t.rindex(")")]
        self.faces = [np.array(f.split(), dtype=int) for f in re.findall(r"\d+\s*\(([^)]*)\)", t)]
        def labels(n):
            t = _body(_read(os.path.join(m, n))); return np.array(t[t.index("(") + 1:t.rindex(")")].split(), dtype=int)
        self.owner = labels("owner"); self.neighbour = labels("neighbour")
        self.n_cells = int(self.owner.max()) + 1
        t = _body(_read(os.path.join(m, "boundary")))
        self.patches = {n: (int(re.search(r"startFace\s+(\d+)", b).group(1)), int(re.search(r"nFaces\s+(\d+)", b).group(1)))
                        for n, b in re.findall(r"([\w.:]+)\s*\{([^}]*)\}", t)}
        self._geometry()

    def _geometry(self):
        # face centres / area vectors and cell centres / volumes, as in primitiveMesh (triangle / pyramid decomposition)
        fc = np.zeros((len(self.faces), 3)); fS = np.zeros_like(fc)
        for i, f in enumerate(self.faces):
            p = self.points[f]; c = p.mean(0); q = np.roll(p, -1, axis=0)
            n = 0.5*np.cross(q - p, c - p); a = np.linalg.norm(n.sum(0)); w = n @ n.sum(0)/max(a, 1e-300)
            fS[i] = n.sum(0); fc[i] = ((p + q + c)/3*w[:, None]).sum(0)/w.sum()
        self.face_centres, self.face_areas = fc, fS
        nI = len(self.neighbour)
        est = np.zeros((self.n_cells, 3)); cnt = np.zeros(self.n_cells)
        np.add.at(est, self.owner, fc); np.add.at(cnt, self.owner, 1)
        np.add.at(est, self.neighbour, fc[:nI]); np.add.at(cnt, self.neighbour, 1)
        est /= cnt[:, None]
        vol = np.zeros(self.n_cells); cc = np.zeros((self.n_cells, 3))
        for cells, sel, s in ((self.owner, slice(None), 1), (self.neighbour, slice(0, nI), -1)):
            v = s*np.einsum("ij,ij->i", fS[sel], fc[sel] - est[cells])/3
            np.add.at(vol, cells, v); np.add.at(cc, cells, v[:, None]*(0.75*fc[sel] + 0.25*est[cells]))
        self.volumes = vol; self.centres = cc/vol[:, None]

    def times(self):
        """Sorted [(float, dirname)] of the written time directories."""
        r = []
        for n in os.listdir(self.path):
            try: r.append((float(n), n))
            except ValueError: pass
        return sorted(r)

    def field(self, time, name):
        """Cell values of a vol field: [n_cells] or [n_cells, 3]. time: directory name or float."""
        if not isinstance(time, str):
            time = min(self.times(), key=lambda t: abs(t[0] - time))[1]
        t = _body(_read(os.path.join(self.path, time, name)))
        return self._values(t[t.index("internalField"):], self.n_cells)

    def patch_field(self, time, name, patch):
        """Face values of a patch (needs a 'value' entry in the written field)."""
        if not isinstance(time, str):
            time = min(self.times(), key=lambda t: abs(t[0] - time))[1]
        t = _body(_read(os.path.join(self.path, time, name))); t = t[t.index("boundaryField"):]
        m = re.search(r"\b%s\s*\{" % re.escape(patch), t); b = t[m.end():]; b = b[b.index("value"):]
        return self._values(b, self.patches[patch][1])

    def patch_faces(self, patch):
        s, n = self.patches[patch]
        return dict(centres=self.face_centres[s:s + n], areas=self.face_areas[s:s + n], owner=self.owner[s:s + n])

    @staticmethod
    def _values(t, n):
        m = re.match(r"\w+\s+(uniform|nonuniform)\s*", t); rest = t[m.end():]
        if m.group(1) == "uniform":
            v = np.array(rest[:rest.index(";")].replace("(", " ").replace(")", " ").split(), dtype=np.float64)
            return np.full(n, v[0]) if len(v) == 1 else np.tile(v, (n, 1))
        m = re.match(r"List<(\w+)>\s*(\d+)\s*\(", rest); cnt = int(m.group(2)); rest = rest[m.end():]
        comp = {"scalar": 1, "vector": 3, "symmTensor": 6, "tensor": 9}[m.group(1)]
        end = rest.index(";"); v = np.array(rest[:end].replace("(", " ").replace(")", " ").split(), dtype=np.float64)
        assert len(v) == cnt*comp and cnt == n, (len(v), cnt, comp, n)
        return v if comp == 1 else v.reshape(cnt, comp)

    def cell_points(self):
        if not hasattr(self, "_cp"):
            s = [set() for _ in range(self.n_cells)]
            for i, f in enumerate(self.faces):
                s[self.owner[i]].update(f.tolist())
                if i < len(self.neighbour): s[self.neighbour[i]].update(f.tolist())
            self._cp = s
        return self._cp

def block_cells(sizes):
    """Cell index arrays [ny,nx] of the blocks of a one-cell-thick blockMesh mesh, sizes = [(nx,ny), ...] in blockMeshDict order (x runs fastest)."""
    out, o = [], 0
    for nx, ny in sizes:
        out.append(o + np.arange(nx*ny).reshape(ny, nx)); o += nx*ny
    return out

def grid_from_cells(case, idx, axes=(0, 1)):
    """Vertex coordinates [1,2,ny+1,nx+1] (float64) of the logical 2D cell array idx [ny,nx] (ny,nx >= 2) of a one-cell-thick mesh.
    idx may join several OpenFOAM blocks (np.concatenate of block_cells arrays, flipped/transposed as needed)."""
    cp = case.cell_points(); ny, nx = idx.shape; assert ny >= 2 and nx >= 2
    z = [a for a in (0, 1, 2) if a not in axes][0]; zmin = case.points[:, z].min(); tol = 1e-9 + 1e-6*np.ptp(case.points[:, z])
    front = set(np.nonzero(case.points[:, z] < zmin + tol)[0].tolist())
    P = [[cp[idx[j, i]] & front for i in range(nx)] for j in range(ny)]
    g = np.zeros((1, 2, ny + 1, nx + 1))
    for j in range(ny + 1):
        for i in range(nx + 1):
            inc = [(b, a) for b in (j - 1, j) for a in (i - 1, i) if 0 <= b < ny and 0 <= a < nx]
            s = set.intersection(*[P[b][a] for b, a in inc])
            if len(s) > 1: # domain edge or corner: drop points that also belong to cells not touching this vertex
                for b in range(max(j - 2, 0), min(j + 2, ny)):
                    for a in range(max(i - 2, 0), min(i + 2, nx)):
                        if (b, a) not in inc: s = s - P[b][a]
            assert len(s) == 1, ("vertex not unique", j, i, s)
            g[0, :, j, i] = case.points[s.pop()][list(axes)]
    return g

# ---------------------------------------------------------------- PICT

def pict_domain(grids, viscosity, names=None, scalars=0, scalar_viscosity=None, dims=2, velocities=None):
    """PICT domain (double precision) with one block per vertex grid [1,dims,(nz+1,)ny+1,nx+1]. Boundaries are PERIODIC by default: close or connect
    all others, then call domain.PrepareSolve(). velocities: optional list of initial velocities [dims,(nz,)ny,nx] (numpy)."""
    import torch, PISOtorch
    dev, dt = torch.device("cuda"), torch.float64
    dom = PISOtorch.Domain(dims, torch.tensor([viscosity], dtype=dt), passiveScalarChannels=scalars, name="Domain", device=dev, dtype=dt)
    if scalar_viscosity is not None: dom.setScalarViscosity(torch.tensor([scalar_viscosity], dtype=dt, device=dev))
    for i, g in enumerate(grids):
        kw = {}
        if velocities is not None: kw["velocity"] = torch.as_tensor(np.ascontiguousarray(velocities[i]), dtype=dt, device=dev)[None].contiguous()
        dom.CreateBlock(vertexCoordinates=torch.as_tensor(np.ascontiguousarray(g), dtype=dt, device=dev).contiguous(), name=names[i] if names else "Block%d" % i, **kw)
    return dom

def pict_sim(domain, dt, prep_fn=None, non_orthogonal=True, pressure_tol=1e-9, advection_tol=1e-10, correctors=2, ortho_steps=1, corrector="FD", **kw):
    """PISO with a fixed time step dt (no sub-stepping) and no file output. Tolerances are ABSOLUTE per-cell residual norms:
    scale them with the fluxes of the case (check a conservation diagnostic and a 10x tighter value)."""
    import PISOtorch_simulation as S
    sim = S.Simulation(domain=domain, time_step=dt, substeps=1, corrector_steps=correctors, prep_fn=prep_fn, non_orthogonal=non_orthogonal,
        advect_non_ortho_steps=ortho_steps, pressure_non_ortho_steps=ortho_steps, pressure_tol=pressure_tol, advection_tol=advection_tol,
        pressure_return_best_result=True, velocity_corrector=corrector, log_interval=0, log_images=False, norm_vel=False, **kw)
    sim.solver_double_fallback = False; sim.preconditionBiCG = False; sim.BiCG_precondition_fallback = True
    return sim

def advance(sim, n):
    """n PISO steps, raises if the simulation reports a failure or produces NaN."""
    import torch
    if not sim.run(n, log_domain=False): raise RuntimeError("PICT simulation step failed")
    for b in sim.domain.getBlocks():
        if not torch.isfinite(b.velocity).all(): raise RuntimeError("NaN in PICT velocity")

def slip_update(domain, walls):
    """Symmetry / slip walls for axis-aligned boundaries: normal velocity 0, tangential velocity = value of the adjacent cell (PICT only has Dirichlet
    velocity boundaries). walls: [(block index, side string like '+y')]. Call from the 'PRE' prep_fn; the boundary must be closed with a varying velocity:
    block.CloseBoundary('+y'); block.getBoundary('+y').makeVelocityVarying()."""
    import torch
    for bi, side in walls:
        b = domain.getBlock(bi); ax = "xyz".index(side[1]); dim = b.velocity.dim() - 1 - ax
        n = b.velocity.size(dim); v = b.velocity.narrow(dim, 0 if side[0] == "-" else n - 1, 1).clone(); v[:, ax] = 0
        b.getBoundary(side).setVelocity(v.contiguous())

def to_np(t): return t.detach().cpu().numpy()

# ---------------------------------------------------------------- metrics

def errors(a, ref, vol=None, scale=None):
    """Differences of field a to ref (same shape, vector components first or scalar). Returns volume-weighted L2 and max norms relative to `scale`
    (default: rms / max magnitude of ref)."""
    a, ref = np.asarray(a, float), np.asarray(ref, float); d = a - ref
    if d.ndim > np.ndim(vol if vol is not None else d): d2, r2 = (d**2).sum(0), (ref**2).sum(0)
    else: d2, r2 = d**2, ref**2
    w = np.ones_like(d2) if vol is None else vol; w = w/w.sum()
    l2, linf = np.sqrt((w*d2).sum()), np.sqrt(d2.max())
    s2, si = (np.sqrt((w*r2).sum()), np.sqrt(r2.max())) if scale is None else (scale, scale)
    return dict(l2=float(l2), linf=float(linf), rel_l2=float(l2/s2), rel_linf=float(linf/si))

def save_metrics(path, d):
    def f(o):
        if isinstance(o, (np.floating, np.integer)): return o.item()
        if isinstance(o, np.ndarray): return o.tolist()
        raise TypeError(type(o))
    with open(path, "w") as fh: json.dump(d, fh, indent=1, default=f)

def vorticity_2d(case, U, bc=None):
    """Cell vorticity from U [n_cells,3] by Green-Gauss on the OpenFOAM mesh (linear face interpolation). Boundary face velocities: bc = {patch: array [n,3] or
    (3,) or 'zeroGradient'}, default zeroGradient. Use it for BOTH solvers so that the vorticities are comparable. PICT fields first go to OpenFOAM cell order:
    U_of = np.zeros((n_cells,3)); U_of[idx,0] = u_pict (for each block)."""
    nI = len(case.neighbour); o, n = case.owner, case.neighbour; Sf = case.face_areas
    d0 = np.abs(np.einsum("ij,ij->i", Sf[:nI], case.face_centres[:nI] - case.centres[o[:nI]])); d1 = np.abs(np.einsum("ij,ij->i", Sf[:nI], case.centres[n] - case.face_centres[:nI]))
    w = (d1/(d0 + d1))[:, None]
    Uf = np.empty((len(o), 3)); Uf[:nI] = w*U[o[:nI]] + (1 - w)*U[n]; Uf[nI:] = U[o[nI:]]
    for p, v in (bc or {}).items():
        if not isinstance(v, str): s, k = case.patches[p]; Uf[s:s + k] = v
    c = np.cross(Sf, Uf); W = np.zeros((case.n_cells, 3)); np.add.at(W, o, c); np.add.at(W, n, -c[:nI])
    return W[:, 2]/case.volumes

# ---------------------------------------------------------------- rendering

BG, INK, MUTED = "#ffffff", "#191919", "#666666"
C_OF, C_PICT, C_REF = "#257de0", "#f47230", "#191919" # OpenFOAM blue, PICT orange, analytical/published reference black

def cmaps():
    from matplotlib.colors import LinearSegmentedColormap as L
    return dict(
        div=L.from_list("pict_div", ["#041d2d", "#0d4a6e", "#3f8fb8", "#f2f1ee", "#df8f74", "#a23b28", "#4a140b"]), # signed fields, zero = neutral
        seq=L.from_list("pict_seq", ["#05121c", "#0d4a6e", "#2f8db3", "#8fd0dc", "#f4efe6"]), # magnitudes, temperature
        smoke=L.from_list("smoke", ["#07131c", "#0d3550", "#1f6d96", "#79b8d6", "#e9f4fa"]))

def style(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#b5b5b5")
    ax.tick_params(colors=MUTED, labelsize=9); ax.grid(True, color="#e8e8e8", lw=0.8); ax.set_axisbelow(True)

class Raster:
    """Barycentric interpolation (weights computed once) from scattered points (cell centres + boundary face centres) to a pixel image."""
    def __init__(self, x, y, xlim, ylim, width, mask=None):
        from scipy.spatial import Delaunay
        self.extent = (xlim[0], xlim[1], ylim[0], ylim[1]); h = int(round(width*(ylim[1] - ylim[0])/(xlim[1] - xlim[0])))
        px = xlim[0] + (np.arange(width) + 0.5)/width*(xlim[1] - xlim[0]); py = ylim[0] + (np.arange(h) + 0.5)/h*(ylim[1] - ylim[0])
        X, Y = np.meshgrid(px, py); q = np.stack([X.ravel(), Y.ravel()], 1); s0 = 1/np.ptp(np.stack([x, y], 1), axis=0).max()
        tri = Delaunay(np.stack([x, y], 1)*s0); s = tri.find_simplex(q*s0); ok = s >= 0
        if mask is not None: ok &= ~mask(q[:, 0], q[:, 1]) # mask(x, y) -> True where nothing is drawn (solids)
        T = tri.transform[s[ok]]; b = np.einsum("ijk,ik->ij", T[:, :2], q[ok]*s0 - T[:, 2])
        self.w = np.concatenate([b, 1 - b.sum(1, keepdims=True)], 1); self.i = tri.simplices[s[ok]]; self.ok = ok; self.shape = (h, width)
    def __call__(self, v):
        out = np.full(self.shape[0]*self.shape[1], np.nan); out[self.ok] = (np.asarray(v)[self.i]*self.w).sum(1); return out.reshape(self.shape)

class Video:
    """Pipe figure frames into an H.264 mp4 (last frame -> <name>_poster.png). with Video(path, fig, fps) as v: ...; v.frame()"""
    def __init__(self, path, fig, fps=25, crf=20):
        self.path, self.fig = path, fig; fig.canvas.draw(); w, h = fig.canvas.get_width_height(); self.size = (w, h)
        self.p = subprocess.Popen([os.environ.get("FFMPEG", "/usr/bin/ffmpeg"), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "%dx%d" % (w, h), "-r", str(fps),
            "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "slow", "-movflags", "+faststart", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", path], stdin=subprocess.PIPE)
    def frame(self):
        self.fig.canvas.draw(); self.p.stdin.write(np.asarray(self.fig.canvas.buffer_rgba()).tobytes())
    def __enter__(self): return self
    def __exit__(self, t, v, tb):
        self.p.stdin.close(); rc = self.p.wait()
        if t is None:
            assert rc == 0, "ffmpeg failed"; self.fig.savefig(os.path.splitext(self.path)[0] + "_poster.png", dpi=self.fig.dpi)

def compare_video(path, raster, of, pict, times, cmap, vmin, vmax, diff_lim, label, unit="", time_label="t = %.2f s", fps=25, panel_w=520, layout=None, outline=None, dpi=100, frame_fn=None):
    """Side-by-side animation OpenFOAM | PICT | difference (PICT - OpenFOAM, own colour scale). of/pict: list of value arrays for `raster`, one per frame.
    layout: 'row' or 'column' (default: column for wide domains). outline(ax): draw solids etc. on each panel. frame_fn(i, axes): called for every frame before it is drawn."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    h, w = raster.shape; asp = h/w
    layout = layout or ("column" if asp < 0.45 else "row"); diff_cmap = cmaps()["div"]
    ph = panel_w*asp; m, top, bar = 26, 58, 62 # px
    n = 3; W, H = (n*panel_w + (n + 1)*m, ph + top + bar) if layout == "row" else (panel_w + 2*m + 90, n*(ph + 34) + top - 6)
    fig = plt.figure(figsize=(W/dpi, H/dpi), dpi=dpi, facecolor=BG); ims = []; axes = []
    first = [raster(of[0]), raster(pict[0]), raster(np.asarray(pict[0]) - np.asarray(of[0]))]
    for k, (t, im0) in enumerate(zip(("OpenFOAM", "PICT", "PICT − OpenFOAM"), first)):
        x0, y0 = (m + k*(panel_w + m), bar) if layout == "row" else (m, H - top - (k + 1)*(ph + 34) + 34)
        ax = fig.add_axes([x0/W, y0/H, panel_w/W, ph/H]); ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("#d9d9d6"); axes.append(ax)
        for s in ax.spines.values(): s.set_color("#b5b5b5")
        kw = dict(cmap=diff_cmap, vmin=-diff_lim, vmax=diff_lim) if k == 2 else dict(cmap=cmap, vmin=vmin, vmax=vmax)
        im = ax.imshow(im0, origin="lower", extent=raster.extent, interpolation="nearest", aspect="equal", **kw); ims.append(im)
        ax.set_xlim(raster.extent[:2]); ax.set_ylim(raster.extent[2:]); ax.set_title(t, fontsize=11, color=INK, loc="left", pad=5)
        if outline: outline(ax)
        ca = fig.add_axes([x0/W, (y0 - 18)/H, panel_w/W, 9/H] if layout == "row" else [(x0 + panel_w + 14)/W, y0/H, 11/W, ph/H])
        cb = fig.colorbar(im, cax=ca, orientation="horizontal" if layout == "row" else "vertical"); cb.outline.set_visible(False); ca.tick_params(labelsize=8, colors=MUTED, length=2)
        if layout == "row": ca.set_xlabel(label + (" difference" if k == 2 else "") + (" [%s]" % unit if unit else ""), fontsize=9, color=MUTED, labelpad=1)
    txt = fig.text(1 - m/W, 1 - 22/H, time_label % times[0], fontsize=11, color=INK, ha="right", va="center")
    if layout != "row": fig.text(m/W, 1 - 22/H, label + (" [%s]" % unit if unit else ""), fontsize=11, color=MUTED, va="center")
    with Video(path, fig, fps) as v:
        for i, (a, b, t) in enumerate(zip(of, pict, times)):
            if frame_fn: frame_fn(i, axes)
            a, b = np.asarray(a), np.asarray(b); ims[0].set_data(raster(a)); ims[1].set_data(raster(b)); ims[2].set_data(raster(b - a)); txt.set_text(time_label % t); v.frame()
    plt.close(fig); return v.size

# ---------------------------------------------------------------- PICT: pressure gradient in the predictor

def add_pressure_predictor(prep_fn=None):
    """Adds the pressure gradient of the previous step to PICT's momentum predictor (as icoFoam / pimpleFoam with momentumPredictor do) through the
    POST_VELOCITY_SETUP hook, PICT itself is unchanged. Stock PICT leaves it out, so H(u*) carries a splitting error that grows with the diffusion number nu*dt/h^2 and
    does not vanish in steady state. It matters for very viscous cases (nu*dt/h^2 > ~0.5); at small diffusion numbers it changes little."""
    import PISOtorch, PISOtorch_simulation as S
    def fn(domain, **kw):
        r = domain.velocityRHS - PISOtorch.ComputePressureGradient(domain, False, 0) # both flat, [dims * total cells]
        domain.setVelocityRHS(r); domain.UpdateDomainData()
    prep_fn = dict(prep_fn or {}); return S.append_prep_fn(prep_fn, "POST_VELOCITY_SETUP", fn)
