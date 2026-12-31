"""NOGPU=1 ../../lib/py_pict.sh video.py <case> <mode>: speed |U| with streamlines (stream function contours), OpenFOAM | PICT | difference, on the tutorial mesh.
The velocity components are interpolated with splines between the cell centres and the wall values (cubic; linear for the clipped cavity)."""
import sys, numpy as np; from scipy.interpolate import RectBivariateSpline; from analyze import *
name, mode = sys.argv[1:3]; c = B.Case("of/tutorial/" + name); o = of_series(name); d = np.load("pict/%s_%s.npz" % (name, mode)); clip = name == "cavityClipped"
xc, yc = [np.unique(np.round(c.centres[:, k], 9)) for k in (0, 1)]; nx, ny = len(xc), len(yc); L = 0.1
ij = np.searchsorted(yc - 1e-7, c.centres[:, 1], side="right") - 1, np.searchsorted(xc - 1e-7, c.centres[:, 0], side="right") - 1
assert len(set(zip(*ij))) == c.n_cells
PX = 520; px = (np.arange(PX) + 0.5)/PX*L; X, Y = np.meshgrid(px, px); solid = (X > 0.06) & (Y < 0.04) if clip else np.zeros_like(X, bool)
def splines(U):
    g = np.zeros((2, ny + 2, nx + 2)); g[0, -1, :] = 1.0; g[0, -1, [0, -1]] = 0.5; g[:, ij[0] + 1, ij[1] + 1] = U.T; k = 1 if clip else 3
    return [RectBivariateSpline(np.r_[0, yc, L], np.r_[0, xc, L], f, kx=k, ky=k) for f in g]
def comps(U): return [f(px, px) for f in splines(U)]
# Stream function on a node grid with psi = 0 on all walls: Laplace(psi) = du/dy - dv/dx from staggered samples of the interpolated velocity, i.e. the closest
# divergence-free field. (Integrating u from the lid does not close at the walls, because cell-centre velocities are not exactly divergence-free.)
N = 250; h = L/N; xn = np.arange(N + 1)*h; xm = xn[:-1] + 0.5*h; XN, YN = np.meshgrid(xn, xn); inner = np.zeros((N + 1, N + 1), bool); inner[1:-1, 1:-1] = True
if clip: inner &= ~((XN > 0.06 - 0.1*h) & (YN < 0.04 + 0.1*h))
from scipy.sparse import diags, identity, kron; from scipy.sparse.linalg import splu
D = diags([1, -2, 1], [-1, 0, 1], (N + 1, N + 1)); A = (kron(D, identity(N + 1)) + kron(identity(N + 1), D)).tocsr()[inner.ravel()][:, inner.ravel()]; LU = splu(A.tocsc())
def stream(U):
    u, v = splines(U); u, v = u(xm, xn), v(xn, xm); b = np.zeros((N + 1, N + 1)); b[1:-1, 1:-1] = ((u[1:] - u[:-1])[:, 1:-1] - (v[:, 1:] - v[:, :-1])[1:-1])*h
    f = np.zeros((N + 1, N + 1)); f[inner] = LU.solve(b[inner])
    if clip: f[(XN > 0.06 + 0.1*h) & (YN < 0.04 - 0.1*h)] = np.nan
    return f
class R:
    shape = (PX, PX); extent = (0, L, 0, L)
    def __call__(self, v): v = np.array(v); v[solid] = np.nan; return v
of, pi, psi = [], [], []
for a, b in zip(o["U"], d["U"]):
    A, C = comps(a), comps(b); of.append(np.hypot(*A)); pi.append(np.hypot(*C))
    psi.append([stream(a), stream(b)])
lim = np.nanmin(psi[-1][0]); neg = np.linspace(lim, 0, 9)[:-1]; pos = np.nanmax(psi[-1][0])*np.array([0.2, 0.6]) if name == "cavityHighRe" else []
levels = np.r_[neg, [p for p in pos if p > 1e-7]]; cs = [None, None]
def frame(i, axes):
    for k in range(2):
        if cs[k] is not None:
            for q in cs[k].collections: q.remove()
        cs[k] = axes[k].contour(XN, YN, psi[i][k], levels=levels, colors="#f4efe6", linewidths=0.9, linestyles="solid", alpha=0.85)
def outline(ax):
    if clip: ax.plot([0.06, 0.06, 0.1], [0, 0.04, 0.04], color="#1e1e1e", lw=1.2)
n = len(o["t"]); fps = {101: 20, 301: 30, 81: 16, 21: 5}[n]
B.compare_video("%s_compare%s.mp4" % (name, "" if mode == "stock" else "_predictor"), R(), of, pi, o["t"], B.cmaps()["seq"], 0, 1, 0.05, "speed |U|", "m/s", time_label="t = %.3f s", fps=fps, outline=outline, frame_fn=frame); print(name, mode, n, "frames")
