"""Validation figure: centre-line profiles at Re=100 vs. Ghia et al. (tutorial mesh), and grid convergence at Re=10."""
import numpy as np; from analyze import *; import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
o = of_series("cavityHighRe")["U"][-1]; P = {m: np.load("pict/cavityHighRe_%s.npz" % m)["U"][-1] for m in MODES}
fig, ax = plt.subplots(1, 3, figsize=(15, 4.9), dpi=130, facecolor=B.BG); C_PRED = "#00b894"
for U, col, lab, kw in ((o, B.C_OF, "OpenFOAM (icoFoam)", dict(lw=2)), (P["stock"], B.C_PICT, "PICT, stock", dict(lw=2, ls=(0, (5, 2)))), (P["predictor"], C_PRED, "PICT + pressure predictor", dict(lw=2, ls=(0, (1.5, 1.5))))):
    s, u, v = profiles(U, 20); ax[0].plot(u, s, color=col, label=lab, **kw); ax[1].plot(s, v, color=col, label=lab, **kw)
ax[0].plot(GU, GY, "o", ms=6, color=B.C_REF, mec="w", mew=1, label="Ghia et al. 1982"); ax[1].plot(GX, GV, "o", ms=6, color=B.C_REF, mec="w", mew=1, label="Ghia et al. 1982")
ax[0].set_xlabel("u / U$_{lid}$ at x = 0.5 d"); ax[0].set_ylabel("y / d"); ax[1].set_xlabel("x / d"); ax[1].set_ylabel("v / U$_{lid}$ at y = 0.5 d")
ax[0].set_title("cavityHighRe (Re = 100, 20 × 20): vertical centre line", loc="left", fontsize=10.5); ax[1].set_title("horizontal centre line", loc="left", fontsize=10.5)
# grid convergence, Re = 10: L2 error against the Richardson-extrapolated OpenFOAM 80/160 solution
def co(u, n=20): k = u.shape[-1]//n; return u.reshape(2, n, k, n, k).mean((2, 4))
O = {}
for N in (20, 40, 80, 160):
    c = B.Case("of/grid%d" % N); O[N] = np.moveaxis(c.field(c.times()[-1][1], "U")[:, :2].reshape(N, N, 2), -1, 0)
ref = (4*co(O[160]) - co(O[80]))/3; err = lambda u: float(np.sqrt(((co(u) - ref)**2).sum(0).mean()))
G = {"OpenFOAM (icoFoam)": ([20, 40, 80], [err(O[N]) for N in (20, 40, 80)], B.C_OF, "-"), "PICT, stock": ([20, 40, 80], [err(np.load("pict/grid%d_c2.npz" % N)["u"]) for N in (20, 40, 80)], B.C_PICT, (0, (5, 2))),
     "PICT + pressure predictor": ([20, 40, 80], [err(np.load("pict/grid%d_c102.npz" % N)["u"]) for N in (20, 40, 80)], C_PRED, (0, (1.5, 1.5)))}
for k, (x, y, col, ls) in G.items(): ax[2].loglog(x, y, color=col, ls=ls, lw=2, marker="o", ms=6, mec="w", label=k)
ax[2].loglog([20, 80], [6e-3, 6e-3/16], color="#9a9a9a", lw=1); ax[2].text(29, 1.25e-3, "2nd order", color=B.MUTED, fontsize=9)
ax[2].set_xticks([20, 40, 80]); ax[2].set_xticklabels(["20", "40", "80"]); ax[2].minorticks_off(); ax[2].set_xlabel("cells per side (Courant number fixed)"); ax[2].set_ylabel("RMS velocity error / U$_{lid}$")
ax[2].set_title("Re = 10: error against the grid-extrapolated solution", loc="left", fontsize=10.5)
for a in ax: B.style(a); a.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig("cavity_validation.png", facecolor=B.BG); print({k: [round(e, 5) for e in v[1]] for k, v in G.items()})
M = json.load(open("metrics.json")); M["grid_convergence_Re10_rms"] = {k: dict(zip(map(str, v[0]), v[1])) for k, v in G.items()}
R = {}
for N in (20, 40, 80):
    c = B.Case("of/re100_%d" % N); R["OpenFOAM_%d" % N] = ghia(c.field(2.5, "U")[:, :2], N)
    for p, m in ((0, "stock"), (1, "predictor")):
        f = "pict/re100_%d_%d.npz" % (N, p)
        if os.path.exists(f): R["PICT_%s_%d" % (m, N)] = ghia(np.moveaxis(np.load(f)["u"], 0, -1).reshape(-1, 2), N)
M["ghia_refinement_Re100"] = R; B.save_metrics("metrics.json", M)
for k, v in R.items(): print("%-20s" % k, {a: round(float(b), 5) for a, b in v.items()})
