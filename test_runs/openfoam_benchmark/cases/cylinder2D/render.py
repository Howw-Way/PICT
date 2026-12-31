"""vorticity animation OpenFOAM | PICT | difference of the developed shedding (extension), Cl phase aligned at the first frame.
usage: render.py <stock|predictor>  -> cylinder2D_compare.mp4 / cylinder2D_compare_predictor.mp4"""
import sys, json, numpy as np, cyl as C, ofbench as B, data as L
v = sys.argv[1]; c = B.Case("of/tutorial"); of, pi = L.of_frames(), L.pict("extension", v); fo = L.of_forces("of/extension"); par = json.load(open("render.json")); T0 = C.D/C.U0
def w(U): return B.vorticity_2d(c, np.concatenate([U, np.zeros((len(U), 1))], 1).astype(float), bc=C.bc_faces(c))*T0
zo = L.crossings(fo["tf"], fo["Cl"]); zp = L.crossings(pi["tf"], pi["Cl"]); a = zo[zo >= of["t"][0]][0]; b = zp[np.argmin(abs(zp - a))]; shift = b - a # PICT time = OpenFOAM time + shift
t = of["t"][(of["t"] + shift <= pi["t"][-1]) & (of["t"] + shift >= pi["t"][0])]; wo, wp = [], []
for x in t:
    wo.append(w(of["U"][np.argmin(abs(of["t"] - x))])); y = x + shift; k = min(max(int(np.searchsorted(pi["t"], y)) - 1, 1), len(pi["t"]) - 3); s = (y - pi["t"][k])/(pi["t"][k + 1] - pi["t"][k])
    q = (-s*(s - 1)*(s - 2)/6, (s + 1)*(s - 1)*(s - 2)/2, -(s + 1)*s*(s - 2)/2, (s + 1)*s*(s - 1)/6) # cubic interpolation between the frames at 1 s
    wp.append(w(sum(q[j]*pi["U"][k - 1 + j].astype(float) for j in range(4))))
d = np.array(wp) - np.array(wo); print(v, "frames", len(t), "shift %.2f s, |w| max %.1f, difference rms %.3f max %.2f, 99.5%% %.2f" % (shift, np.abs(wo).max(), np.sqrt((d**2).mean()), np.abs(d).max(), np.percentile(np.abs(d), 99.5)), flush=True)
n = len(c.centres); ff = []; xs, ys, own = [c.centres[:, 0]], [c.centres[:, 1]], [np.arange(n)]
for p in ("inlet", "outlet", "topAndBottom", "cylinder"): f = c.patch_faces(p); xs.append(f["centres"][:, 0]); ys.append(f["centres"][:, 1]); own.append(f["owner"])
x, y, own = np.concatenate(xs)/C.D, np.concatenate(ys)/C.D, np.concatenate(own); lim = (c.points[:, 0].min()/C.D, c.points[:, 0].max()/C.D), (c.points[:, 1].min()/C.D, c.points[:, 1].max()/C.D)
ra = B.Raster(x, y, *lim, 760, mask=lambda x, y: x*x + y*y < 0.25)
def outline(ax):
    import matplotlib.patches as P; ax.add_patch(P.Circle((0, 0), 0.5, fc="#d9d9d6", ec="#191919", lw=0.8))
out = "cylinder2D_compare%s.mp4" % ("" if v == "stock" else "_predictor")
print(B.compare_video(out, ra, [i[own] for i in wo], [i[own] for i in wp], (t - t[0])/T0, B.cmaps()["div"], -par["wmax"], par["wmax"], par["dmax"], "vorticity", "U/D", time_label="t U/D = %.2f", fps=25, panel_w=760, layout="row" if par.get("row") else None, outline=outline), out)
np.savez("render_%s.npz" % v, t=t, shift=shift, drms=np.sqrt((d**2*c.volumes).sum(1)/c.volumes.sum()), wrms=np.sqrt((np.array(wo)**2*c.volumes).sum(1)/c.volumes.sum()))
