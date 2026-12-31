"""porous_blockage_validation.png: probe signal, mean / rms profiles, drag and Strouhal number under refinement, growth of the antisymmetric mode for the four D"""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "../../lib")); import ofbench as B; from stats import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
C_PRED = "#8a5bd6"; ok = lambda k, n: os.path.exists("%s/%s_npz/%s.npz" % (HERE, k, n))
fig, ax = plt.subplots(2, 3, figsize=(15.5, 8.6), dpi=120, facecolor=B.BG)
for a in ax.flat: B.style(a)
S = [("of", "linP_D1000", "OpenFOAM, Gauss linear", B.C_OF, "-"), ("of", "lustP_D1000", "OpenFOAM, LUST (tutorial scheme)", B.C_OF, ":"), ("pict", "linP_D1000_stock_of_end200", "PICT stock", B.C_PICT, "--"), ("pict", "linP_D1000_pred_of_end200", "PICT predictor", C_PRED, "-.")]
S = [s for s in S if ok(s[0], s[1])]; D = {s[1]: load(s[0], s[1]) for s in S}
a = ax[0, 0]
for k, n, l, c, st in S: t, y = signal(D[n]); a.plot(t, y, st, color=c, lw=1.6, label=l)
a.set_xlim(0, 50); a.set_ylim(-1.5, 1.05); a.set_xlabel("t [s]"); a.set_ylabel("v(3.06, 0) [m/s]"); a.set_title("Onset from the same start perturbation, D = 1000", fontsize=11, loc="left"); a.legend(fontsize=8.5, frameon=False, loc="lower left")
for a, q, nm in ((ax[0, 1], 0, "mean u [m/s]"), (ax[0, 2], 3, "rms of v [m/s]")):
    for k, n, l, c, st in S:
        p = profiles(D[n], (1.0, 2.0, 4.0), 140, 200)
        for X in (1.0, 2.0, 4.0): a.plot(p[X][:, q], p["y"], st, color=c, lw=1.6, label=l if X == 1.0 else None)
    a.set_xlabel(nm); a.set_ylabel("y [m]"); a.set_ylim(-2, 2); a.set_title("%s at x = 1, 2, 4 m (t = 140..200)" % nm.split(" [")[0].capitalize(), fontsize=11, loc="left")
M = json.load(open(HERE + "/metrics.json"))
a = ax[1, 0]
for k, tm, l, c, st in (("of", "linP_D%d", "OpenFOAM, Gauss linear", B.C_OF, "-"), ("pict", "linP_D%d_stock%s", "PICT stock", B.C_PICT, "--"), ("pict", "linP_D%d_pred%s", "PICT predictor", C_PRED, "-.")):
    for DD in (200, 500, 1000):
        n = tm % DD if k == "of" else tm % (DD, {200: "_of_end60", 500: "_of_end200", 1000: "_of_end200"}[DD])
        if ok(k, n):
            t, e = envelope(*signal(load(k, n))); a.semilogy(t, e, st, color=c, lw=1.6, label=l if DD == 1000 else None)
for DD, x, y in ((1000, 130, 1.1), (500, 130, 2.6e-2), (200, 42, 1e-6)): a.text(x, y, "D = %d" % DD, fontsize=9, color=B.MUTED)
a.set_xlim(0, 200); a.set_ylim(1e-9, 3); a.set_xlabel("t [s]"); a.set_ylabel("amplitude of v(3.06, 0) [m/s]"); a.set_title("Regimes: decay (D = 200), near neutral (500), shedding (1000)", fontsize=11, loc="left"); a.legend(fontsize=8.5, frameon=False, loc="lower right")
pub = M["published_porous_square_Da1e-3"]; R = [(k, v, c, m) for k, c, m in (("OpenFOAM", B.C_OF, "o"), ("PICT stock", B.C_PICT, "s"), ("PICT pred", C_PRED, "^")) for v in [pub.get(k)] if v]
a = ax[1, 1]; a.axhline(1.825, color=B.C_REF, lw=1.4, label="Kulkarni 2026, L/h = 48: 1.825"); a.axhline(1.817, color=B.C_REF, lw=1.4, ls=":", label="Anirudh & Dhinakaran 2018: 1.817")
for k, v, c, m in R:
    h = [1/16.0] + ([1/32.0] if "CD_Re40_n2" in v else []); y = [v["CD_Re40"]] + ([v["CD_Re40_n2"]] if "CD_Re40_n2" in v else []); a.plot(h, y, m + "-", color=c, ms=7, lw=1.6, mfc="none" if m != "o" else c, label=k.replace("pred", "predictor"))
a.set_xlim(0, 0.07); a.set_xlabel("cell size at the body h/L [-]"); a.set_ylabel("drag coefficient $C_D$ [-]"); a.set_ylim(1.74, 1.84); a.set_title("Published case: steady drag, Da = 1e-3, Re = 40", fontsize=11, loc="left"); a.legend(fontsize=8.5, frameon=False, loc="lower left")
a = ax[1, 2]; a.axhline(0, color="#b5b5b5", lw=1); a.axvline(42.84, color=B.C_REF, lw=1.4, label="critical Re, Kulkarni 2026: 42.84"); a.axvspan(41, 42, color=B.C_REF, alpha=0.15, lw=0, label="critical Re, Anirudh & Dhinakaran 2018: 41..42")
for k, v, c, m in R: a.plot([40, 46], [1e3*v["sigma_Re40"], 1e3*v["sigma_Re46"]], m + "-", color=c, ms=7, lw=1.6, mfc="none" if m != "o" else c, label=k.replace("pred", "predictor"))
a.set_xlabel("Re [-]"); a.set_ylabel("growth rate [1e-3 U/L]"); a.set_title("Published case: onset of shedding, Da = 1e-3", fontsize=11, loc="left"); a.legend(fontsize=8.5, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(HERE + "/porous_blockage_validation.png"); print("plot done")
