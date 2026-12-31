"""cylinder2D_validation.png: lift and drag histories of the extension, tutorial phase differences, St / Cd / Cl amplitude against published values"""
import json, numpy as np, cyl as C, ofbench as B, data as L
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
M = json.load(open("metrics.json")); T0 = C.D/C.U0; of = L.of_forces("of/extension"); ps, pp = [L.pict("extension", v, fields=False) for v in ("stock", "predictor")]
S = M["extension_statistics"]; ref = M["published"]["BEHR"]; R0 = 10.0; te = min(f["tf"][-1] for f in (of, ps, pp))
fig = plt.figure(figsize=(15, 9.6), dpi=130, facecolor=B.BG); gs = fig.add_gridspec(2, 6, hspace=0.36, wspace=0.95, left=0.055, right=0.985, top=0.93, bottom=0.075)
def lines(ax, k, m=None):
    for f, c, ls, lw, l in ((of, B.C_OF, "-", 2.6, "OpenFOAM"), (ps, B.C_PICT, "-", 1.2, "PICT stock"), (pp, B.C_PICT, "--", 1.2, "PICT predictor")): ax.plot(f["tf"][::4]/T0, f[k][::4], ls, color=c, lw=lw, label=l)
a = fig.add_subplot(gs[0, :3]); lines(a, "Cl"); a.set(xlabel="t U/D", ylabel="lift coefficient", xlim=(200/T0, te/T0)); a.set_title("Lift: growth and saturation of the shedding (perturbed at t U/D = %.1f)" % (200/T0), loc="left", fontsize=10.5); a.legend(frameon=False, fontsize=9, loc="upper left")
a2 = fig.add_subplot(gs[0, 3:]); lines(a2, "Cd"); a2.set(xlabel="t U/D", ylabel="drag coefficient", xlim=(200/T0, te/T0)); a2.set_title("Drag, wall pressure = wall-cell pressure in both solvers", loc="left", fontsize=10.5); a2.legend(frameon=False, fontsize=9, loc="upper left")
ax = [a, a2]
for k, (q, n) in enumerate((("St", "Strouhal number"), ("Cd", "mean drag coefficient"), ("Cl_amp", "lift amplitude"))):
    b = fig.add_subplot(gs[1, 2*k:2*k + 2]); ax.append(b); x = np.array(ref["A"])/2
    for y, mk, l in zip(ref[q], ("s", "D"), ("Behr et al. 1995, velocity-pressure", "Behr et al. 1995, velocity-pressure-stress")): b.plot(x, y, "-", marker=mk, ms=5, color=B.C_REF, lw=1, mfc="none", label=l)
    for name, c, mk, ms, l in (("OpenFOAM", B.C_OF, "o", 10, "OpenFOAM"), ("PICT stock", B.C_PICT, "x", 9, "PICT stock"), ("PICT predictor", B.C_PICT, "+", 11, "PICT predictor")): b.plot([R0/2], [S[name][q]], mk, ms=ms, mfc="none", mew=1.8, color=c, label=l, ls="none")
    b.set(xlabel="distance cylinder centre to side wall / D", ylabel=n); b.set_title(n[0].upper() + n[1:] + ", Re = 100", loc="left", fontsize=10.5)
    if k == 0: b.legend(frameon=False, fontsize=8.5)
for b in ax: B.style(b)
fig.savefig("cylinder2D_validation.png"); print("ok")
