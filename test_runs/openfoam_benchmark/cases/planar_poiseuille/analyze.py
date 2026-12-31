"""metrics.json and planar_poiseuille_validation.png: OpenFOAM and PICT against the exact start-up solution, each other and 1D replicas of the two discretisations."""
import sys, os, numpy as np
sys.path.insert(0, "../../lib"); import ofbench as B, exact as E
from model1d import model
of = {n: np.load("of_npz/%s.npz" % n) for n in ("tutorial", "dt2", "dt4", "euler", "long")}
PN = ["%s_%s" % (k, v) for k in ("half", "full", "extrap") for v in ("stock", "predictor", "stock_dt2", "stock_dt4")] + ["full_stock_tight", "full_stock_long", "half_stock_long"]
pi = {n: np.load("pict/%s.npz" % n) for n in PN}
yf, y = of["tutorial"]["yf"], of["tutorial"]["y"]; h = np.diff(yf); assert all(np.allclose(d["yf"], yf, atol=1e-9) for d in list(of.values()) + list(pi.values()))
TT = (0.25, 0.5, 1.0, 1.5, 2.0); M = {"exact_solution_checks": E.check()}
def at(d, t): i = int(np.argmin(np.abs(d["t"] - t))); assert abs(d["t"][i] - t) < 1e-9, (t, d["t"][i]); return d["u"][i]
def err(u, r): return B.errors(u, r, h)
def summary(d, times=TT):
    r = {"t=%g" % t: {k: v for k, v in err(at(d, t), E.u_exact(y, t)).items() if k.startswith("rel")} for t in times}
    s = d["t"] > 0.02; ue = E.u_exact(y[-1], d["t"]); r["probe_cell_last"] = float(d["u"][-1, -1]); r["probe_exact_last"] = float(ue[-1]); r["probe_rel_err_last"] = float(d["u"][-1, -1]/ue[-1] - 1)
    r["probe_max_abs_err"] = float(np.abs(d["u"][:, -1] - ue).max()); r["flow_rate_rel_err_last"] = float((d["u"][-1]*h).sum()/(E.u_mean(yf, d["t"][-1])*h).sum() - 1); return r
M["openfoam"] = {n: summary(d, (25.0,) if n == "long" else TT) for n, d in of.items()}; M["pict"] = {n: summary(d, (25.0,) if n.endswith("long") else TT) for n, d in pi.items()}
for n, d in pi.items(): M["pict"][n].update(vmax=float(d["vmax"].max()), x_variation_or_asymmetry=float(d["xvar"].max()), pressure_range=float(d["prange"].max()))
M["openfoam_vmax"], M["openfoam_p_range"] = float(of["tutorial"]["vmax"]), float(np.ptp(of["tutorial"]["p"], axis=1).max())
M["pict_vs_openfoam_tutorial"] = {n: {"t=%g" % t: {k: v for k, v in err(at(pi[n], t), at(of["tutorial"], t)).items() if k.startswith("rel")} for t in TT} for n in PN if not n.endswith("long")}
M["pict_stock_vs_predictor_max_diff"] = {k: float(np.abs(pi[k + "_stock"]["u"] - pi[k + "_predictor"]["u"]).max()) for k in ("half", "full", "extrap")}
M["steady_t25"] = dict(exact_at_t25=float(E.u_exact(y[-1], 25.0)), openfoam=float(of["long"]["u"][-1, -1]), pict_full=float(pi["full_stock_long"]["u"][-1, -1]), pict_half=float(pi["half_stock_long"]["u"][-1, -1]))
# which discretisation gives which result: 1D replicas
D = {}
for lab, d, a in (("openfoam tutorial = 1/|d| flux, backward", of["tutorial"], ("of", "sym", "backward")), ("openfoam euler = 1/|d| flux, Euler", of["euler"], ("of", "sym", "euler")),
        ("pict full = mean metric flux, Euler", pi["full_stock"], ("pict", "sym", "euler")), ("pict half = mean metric flux, Euler, centreline lagged one step", pi["half_stock"], ("pict", "lag", "euler"))):
    D[lab] = float(np.abs(model(yf, 0.005, 400, *a, every=1) - d["u"]).max())
D["effect of the face metric alone (pict vs 1/|d| flux, Euler, sym), rel_l2 at t=2"] = err(model(yf, .005, 400, "pict", "sym", "euler")[-1], model(yf, .005, 400, "of", "sym", "euler")[-1])["rel_l2"]
D["effect of Euler vs backward alone, rel_l2 at t=2"] = err(model(yf, .005, 400, "of", "sym", "euler")[-1], model(yf, .005, 400, "of", "sym", "backward")[-1])["rel_l2"]
D["effect of the lagged centreline alone, rel_l2 at t=2"] = err(model(yf, .005, 400, "pict", "lag", "euler")[-1], model(yf, .005, 400, "pict", "sym", "euler")[-1])["rel_l2"]
def grid(n): r = 4**(1/(n - 1)); q = r**np.arange(n); return np.r_[0, np.cumsum(q/q.sum())]
D["spatial error of the two fluxes (replica, dt=1.25e-3 backward, t=2, rel_l2) on 20/40/80/160 cells"] = {s: [float(B.errors(model(grid(n), 1.25e-3, 1600, s, "sym", "backward", every=1600)[-1], E.u_exact(0.5*(grid(n)[1:] + grid(n)[:-1]), 2.0), np.diff(grid(n)))["rel_l2"]) for n in (20, 40, 80, 160)] for s in ("of", "pict")}
M["replicas_max_abs_difference"] = D
# discrete momentum budget: storage = K h - wall shear, every step (Euler: PICT; backward: OpenFOAM)
def budget(d, dt, bdf2):
    q = (d["u"]*h).sum(1); w = E.NU*d["u"][:, 0]/(h[0]/2); st = (q[1:] - q[:-1])/dt
    if bdf2: st[1:] = (1.5*q[2:] - 2*q[1:-1] + 0.5*q[:-2])/dt
    return float(np.abs(st - (E.K - w[1:])).max()/E.K)
M["momentum_budget_residual_max_over_K"] = {"openfoam_tutorial": budget(of["tutorial"], .005, True), "openfoam_euler": budget(of["euler"], .005, False), "pict_full_stock": budget(pi["full_stock"], .005, False), "pict_half_stock (lagged centreline = spurious drag)": budget(pi["half_stock"], .005, False), "pict_extrap_stock": budget(pi["extrap_stock"], .005, False)}
o = lambda a: [float(np.log2(a[0]/a[1])), float(np.log2(a[1]/a[2]))]; e2 = lambda d: err(at(d, 2.0), E.u_exact(y, 2.0))["rel_l2"]
M["time_refinement_rel_l2_t2"] = {"openfoam": [e2(of[n]) for n in ("tutorial", "dt2", "dt4")], **{"pict_" + k: [e2(pi["%s_stock%s" % (k, s)]) for s in ("", "_dt2", "_dt4")] for k in ("half", "full", "extrap")}}
B.save_metrics("metrics.json", M)
if __name__ == "__main__":
    import json; print(json.dumps(M, indent=1))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.7), dpi=130, gridspec_kw=dict(wspace=0.27, left=0.05, right=0.985, top=0.86, bottom=0.13)); yy = np.linspace(0, 1, 300)
    for t in (0.25, 0.5, 1.0, 1.5, 2.0):
        ax[0].plot(E.u_exact(yy, t), yy, color=B.C_REF, lw=1.2, label="exact" if t == 2 else None); ax[0].plot(at(of["tutorial"], t)[::2], y[::2], "o", ms=6, mfc="none", color=B.C_OF, mew=1.4, label="OpenFOAM" if t == 2 else None)
        ax[0].plot(at(pi["full_stock"], t)[1::2], y[1::2], "x", ms=5, color=B.C_PICT, mew=1.6, label="PICT, mirrored channel" if t == 2 else None); ax[0].plot(at(pi["half_stock"], t), y, ":", color=B.C_PICT, lw=1.6, label="PICT, slip_update centreline" if t == 2 else None); ax[0].text(E.u_exact(1., t), 1.015, "%g s" % t, ha="center", fontsize=8.5, color=B.MUTED)
    ax[0].set(xlabel="u [m/s]", ylabel="y [m]", ylim=(0, 1.0), xlim=(0, 11.5)); ax[0].legend(frameon=False, fontsize=9, loc="lower right"); ax[0].set_title("Velocity profiles, PICT stock (wall y = 0, centreline y = 1)", fontsize=10.5, loc="left", pad=17)
    tt = of["tutorial"]["t"]; ue = E.u_exact(y[-1], tt); ax[1].plot(tt, ue, color=B.C_REF, lw=1.3, label="exact"); ax[1].plot(tt[::25], of["tutorial"]["u"][::25, -1], "o", ms=6, mfc="none", color=B.C_OF, mew=1.4, label="OpenFOAM")
    ax[1].plot(tt[12::25], pi["full_stock"]["u"][12::25, -1], "x", ms=5, color=B.C_PICT, mew=1.6, label="PICT, mirrored channel"); ax[1].plot(tt, pi["half_stock"]["u"][:, -1], ":", color=B.C_PICT, lw=1.6, label="PICT, slip_update centreline"); ax[1].set(xlabel="t [s]", ylabel="u at the tutorial's probe [m/s]", xlim=(0, 2.03), ylim=(0, 10)); ax[1].legend(frameon=False, fontsize=9, loc="upper left"); ax[1].set_title("Probe signal (cell at the centreline)", fontsize=10.5, loc="left")
    for n, ls, c, l in (("tutorial", "-", B.C_OF, "OpenFOAM (backward)"), ("euler", "--", B.C_OF, "OpenFOAM, Euler (extension)")): ax[2].plot(tt[1:], np.abs(of[n]["u"][1:, -1] - ue[1:]), ls, color=c, lw=1.6, label=l)
    for n, ls, l in (("half_stock", ":", "PICT, slip_update centreline"), ("full_stock", "-", "PICT, mirrored channel"), ("extrap_stock", "--", "PICT, extrapolated centreline")): ax[2].plot(tt[1:], np.abs(pi[n]["u"][1:, -1] - ue[1:]), ls, color=B.C_PICT, lw=1.6, label=l)
    ax[2].set_yscale("log"); ax[2].set(xlabel="t [s]", ylabel="|u - exact| at the probe [m/s]", xlim=(0, 2.03)); ax[2].legend(frameon=False, fontsize=8.5, loc="lower right"); ax[2].set_title("Probe error (PICT stock; predictor is identical)", fontsize=10.5, loc="left")
    for a in ax: B.style(a)
    fig.savefig("planar_poiseuille_validation.png")
