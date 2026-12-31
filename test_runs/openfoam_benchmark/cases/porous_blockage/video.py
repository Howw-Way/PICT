"""usage: video.py <out name> <openfoam run> <pict run> [t_end] [t_shift_pict]. Vorticity (same Green-Gauss formula for both), whole domain, one frame per 0.5 time units."""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "../../lib")); import ofbench as B; from stats import load
from matplotlib.patches import Rectangle
out, of, pi = sys.argv[1:4]; tend = float(sys.argv[4]) if len(sys.argv) > 4 else 120
c = B.Case(os.path.join(HERE, "of/linP_D1000")); a, b = load("of", of), load("pict", pi); n = int(min(tend/0.5, len(a["U"]) - 1, len(b["U"]) - 1)) + 1
bc = {"inlet": np.array([1.0, 0, 0])}; pad = lambda u: np.concatenate([u.astype(float), np.zeros((len(u), 1))], 1)
bf = [c.patch_faces(p) for p in ("inlet", "outlet", "top", "bottom")]; own = np.concatenate([f["owner"] for f in bf]); fc = np.concatenate([f["centres"] for f in bf])
r = B.Raster(np.concatenate([c.centres[:, 0], fc[:, 0], [-2, 6, 6, -2]]), np.concatenate([c.centres[:, 1], fc[:, 1], [-2, -2, 2, 2]]), (-2, 6), (-2, 2), 640)
corner = [int(np.argmin((c.centres[:, 0] - x)**2 + (c.centres[:, 1] - y)**2)) for x, y in ((-2, -2), (6, -2), (6, 2), (-2, 2))]
def w(u): v = B.vorticity_2d(c, pad(u), bc); return np.concatenate([v, v[own], v[corner]])
A = [w(a["U"][i]) for i in range(1, n)]; P = [w(b["U"][i]) for i in range(1, n)]; t = [0.5*i for i in range(1, n)]
for q in (5, 20, 40, 60, 100, n - 2): q = min(q, n - 2); print("t %.1f max|w| OF %.2f PICT %.2f max diff %.2f" % (t[q], np.abs(A[q]).max(), np.abs(P[q]).max(), np.abs(P[q] - A[q]).max()))
size = B.compare_video(os.path.join(HERE, out + ".mp4"), r, A, P, t, B.cmaps()["div"], -4, 4, 1.0, "vorticity", "1/s", "t = %.1f s", fps=20, panel_w=640, layout="row", outline=lambda ax: ax.add_patch(Rectangle((-0.5, -0.5), 1, 1, fill=False, ec="#191919", lw=1.2, ls=(0, (3, 2)))))
print(out, len(t), "frames", size)
import matplotlib; matplotlib.use("Agg")
