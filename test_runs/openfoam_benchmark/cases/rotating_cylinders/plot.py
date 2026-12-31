"""rotating_cylinders_validation.png from the npz files and metrics.json (run analyze.py first)"""
import json; from geom import *; import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
M = json.load(open("metrics.json")); D = Diag(B.Case("of/tutorial")); L = lambda f: dict(np.load(f)); tut, sim, pim, st, pr = L("of_npz/tutorial.npz"), L("of_npz/simple40.npz"), L("of_npz/pimple40.npz"), L("pict/s40.npz"), L("pict/p40.npz")
rr = np.linspace(1, 2, 300); one = np.arange(40)*40 + 20 # one radial line of cells
fig, ax = plt.subplots(2, 2, figsize=(12.6, 9.4), dpi=120, gridspec_kw=dict(hspace=0.3, wspace=0.22, left=0.07, right=0.985, top=0.95, bottom=0.07)); ax = ax.ravel(); r = D.r[one]
ku = dict(ms=6.5, mfc="none", mew=1.4)
def pts(a, f, lab=True):
    a.plot(r[::3], f(sim)[one][::3], "o", color=B.C_OF, label="OpenFOAM (converged)" if lab else None, **ku); a.plot(r[1::3], f(st)[one][1::3], "x", color=B.C_PICT, ms=6, mew=1.7, label="PICT stock" if lab else None)
    a.plot(r[2::3], f(pr)[one][2::3], "^", color=B.C_PICT, label="PICT predictor" if lab else None, **ku)
ax[0].plot(rr, E.u_steady(rr), color=B.C_REF, lw=1.3, label="exact (Taylor)"); pts(ax[0], lambda d: D.ut(d["U_end"])); ax[0].set(xlabel="r [m]", ylabel="azimuthal velocity [m/s]", xlim=(1, 2), ylim=(0, 102)); ax[0].set_title("Steady velocity, tutorial mesh", fontsize=11, loc="left")
pe = E.p_steady(D.r); off = (pe*D.V).sum()/D.V.sum(); ax[1].plot(rr, E.p_steady(rr) - off, color=B.C_REF, lw=1.3, label="exact"); pts(ax[1], lambda d: D.pm(d["p_end"])); ax[1].set(xlabel="r [m]", ylabel="p - mean(p) [m$^2$/s$^2$]", xlim=(1, 2)); ax[1].set_title("Steady pressure, tutorial mesh", fontsize=11, loc="left")
for t in (0.004, 0.02, 0.05, 0.1, 0.4):
    i = int(np.argmin(np.abs(pim["t"] - t))); j = int(np.argmin(np.abs(st["t"] - t))); l = t == 0.4; ax[2].plot(rr, E.u_exact(rr, t), color=B.C_REF, lw=1.2, label="exact start-up (Bessel series)" if l else None)
    ax[2].plot(r[::3], D.ut(pim["U"][i])[one][::3], "o", color=B.C_OF, label="OpenFOAM pimpleFoam" if l else None, **ku); ax[2].plot(r[1::3], D.ut(st["U"][j])[one][1::3], "x", color=B.C_PICT, ms=6, mew=1.7, label="PICT stock" if l else None); ax[2].plot(r[2::3], D.ut(pr["U"][j])[one][2::3], "^", color=B.C_PICT, label="PICT predictor" if l else None, **ku)
    k = np.searchsorted(-E.u_exact(rr, t), -30.); ax[2].annotate("%g s" % t, (rr[k], 30), xytext=(4, 3), textcoords="offset points", fontsize=8.5, color=B.MUTED)
ax[2].set(xlabel="r [m]", ylabel="azimuthal velocity [m/s]", xlim=(1, 2), ylim=(0, 102)); ax[2].set_title("Start-up from rest (extension, not the tutorial)", fontsize=11, loc="left")
n = np.array([20, 40, 80]); g = lambda S, ks: [M[S][k]["u_l2"] for k in ks]
ax[3].loglog(n, g("steady_openfoam", ["simple20", "simple40", "simple80"]), "-o", color=B.C_OF, label="OpenFOAM (converged)", **ku); ax[3].loglog([40], [M["steady_openfoam"]["tutorial"]["u_l2"]], "s", color=B.C_OF, ms=7, label="OpenFOAM tutorial, 1000 iterations")
ax[3].loglog(n, g("steady_pict", ["s20", "s40", "s80"]), "--x", color=B.C_PICT, ms=7, mew=1.7, label="PICT stock"); ax[3].loglog(n, g("steady_pict", ["p20", "p40", "p80"]), "-^", color=B.C_PICT, label="PICT predictor", **ku)
e0 = M["steady_openfoam"]["simple20"]["u_l2"]; ax[3].loglog(n, 0.45*e0*(20/n)**2, ":", color=B.MUTED, lw=1.2, label="slope -2"); ax[3].set(xlabel="cells per quadrant and across the gap", ylabel="velocity error, L2 / 100 m/s"); ax[3].set_xticks(n); ax[3].set_xticklabels(["20", "40\n(tutorial)", "80"]); ax[3].minorticks_off(); ax[3].set_title("Grid convergence of the steady state", fontsize=11, loc="left")
for a in ax: B.style(a); a.legend(frameon=False, fontsize=9)
fig.savefig("rotating_cylinders_validation.png")
