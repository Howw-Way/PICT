"""PICT vs OpenFOAM: metrics.json. usage: NOGPU=1 ../../lib/py_pict.sh analyze.py"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "../../lib")); import ofbench as B; from stats import *
has = lambda k, n: os.path.exists("%s/%s_npz/%s.npz" % (HERE, k, n)); C = {}
def L(k, n):
    if (k, n) not in C: C[k, n] = load(k, n)
    return C[k, n]
def ferr(a, b, times): # velocity error of a relative to U_inf = 1 and pressure (minus volume mean) relative to rms of b
    r = {}
    for t in times:
        i, j = int(round(t/0.5)), int(round(t/0.5))
        if i >= len(a["U"]) or j >= len(b["U"]): continue
        V = b["V"]; e = B.errors(a["U"][i].T.astype(float), b["U"][j].T.astype(float), V, scale=1.0); p, q = a["p"][i].astype(float), b["p"][j].astype(float); p = p - np.average(p, weights=V); q = q - np.average(q, weights=V)
        r["%g" % t] = dict(U_l2=e["l2"], U_linf=e["linf"], p_rel_l2=B.errors(p, q, V)["rel_l2"] if t > 0 else None)
    return r
XS = (1.0, 2.0, 4.0)
def onset(d, level=0.1): # first time the antisymmetric probe signal exceeds level
    t, s = signal(d); j = np.nonzero((np.abs(s) > level) & (t > 5))[0]; return float(t[j[0]]) if len(j) else None
M = {}
PV = ("stock", "pred"); T0 = (0.5, 1, 2, 5, 10, 20, 30, 40, 60, 80, 100)
# 1 unperturbed start: tutorial as shipped (LUST) and with Gauss linear
s = M["unperturbed_start"] = {}
for o in ("tutorial", "lin", "tutorial_tight", "tutorial_long"): s["OpenFOAM " + o] = dict(onset_t=onset(L("of", o)), growth=growth(L("of", o), 1e-5, 0.1, 10), last40=periodic(L("of", o), L("of", o)["th"][-1] - 40, 1e9))
for v in PV:
    n = "tutorial_long_" + v
    if has("pict", n):
        d = L("pict", n); s["PICT " + v] = dict(onset_t=onset(d), growth=growth(d, 1e-7, 0.1, 10), last40=periodic(d, d["th"][-1] - 40, 1e9), vs_tutorial=ferr(d, L("of", "tutorial"), T0), vs_OpenFOAM_linear=ferr(d, L("of", "lin"), T0))
# 2 perturbed start, D = 1000
s = M["perturbed_start_D1000"] = {}; ref = L("of", "linP_D1000")
for k, n in [("of", "linP_D1000"), ("of", "linZgP_D1000"), ("of", "lustP_D1000")] + [("pict", x) for x in ("linP_D1000_stock_of_end200", "linP_D1000_pred_of_end200", "linP_D1000_stock_of_zg_end150", "linP_D1000_stock_of_slipx_end150", "lustP_D1000_stock_of_lust_end200", "linP_D1000_stock_exp_end120", "linP_D1000_stock_imp_end120", "linP_D1000_stock_scl_end120", "linP_D1000_stock_of_tol10_end40")]:
    if not has(k, n): continue
    d = L(k, n); T = min(200, d["th"][-1]); r = s[k + " " + n] = dict(onset_t=onset(d, 0.2), growth=growth(d, 5e-3, 0.2, 8), periodic=periodic(d, T - 60, T))
    base = "lustP_D1000" if "lust" in n and k == "pict" else ("linZgP_D1000" if "_zg" in n else "linP_D1000")
    if k == "pict": r["vs_OpenFOAM"] = base; r["errors"] = ferr(d, L("of", base), T0)
    if "tol10" in n or "slipx" in n: r["errors_vs_PICT_stock_default"] = ferr(d, L("pict", "linP_D1000_stock_of_end200"), T0)
# 3 profiles
s = M["profiles_x1_x2_x4_t140_200"] = {}; q0 = profiles(L("of", "linP_D1000"), XS, 140, 200); ql = profiles(L("of", "lustP_D1000"), XS, 140, 200)
def pdiff(a, b): return {"%g" % X: dict(zip(("u_mean", "v_mean", "u_rms", "v_rms"), np.sqrt(((a[X] - b[X])**2).mean(0)).tolist())) for X in XS}
s["OpenFOAM LUST - OpenFOAM linear"] = pdiff(ql, q0); s["scale: max u deficit, max u_rms, max v_rms at x=2 (OpenFOAM linear)"] = [1 - q0[2.0][:, 0].min(), q0[2.0][:, 2].max(), q0[2.0][:, 3].max()]
for v in PV:
    n = "linP_D1000_%s_of_end200" % v
    if has("pict", n): q = profiles(L("pict", n), XS, 140, 200); s["PICT %s - OpenFOAM linear" % v] = pdiff(q, q0); s["PICT %s - OpenFOAM LUST" % v] = pdiff(q, ql)
    n = "lustP_D1000_%s_of_lust_end200" % v
    if has("pict", n): s["PICT+LUST %s - OpenFOAM LUST" % v] = pdiff(profiles(L("pict", n), XS, 140, 200), ql)
# 4 regimes
s = M["regimes"] = {}
def regime(d):
    T = d["th"][-1]; t, y = signal(d); w = t > T - 20; a = np.abs(y[w]).max(); g = growth(d, 1e-6, 0.3, 30 if T > 150 else 10); p = periodic(d, T - 60, T)
    return dict(v_amp_end=float(a), t_end=float(T), growth=g, CD=p["CD"], CL_rms=p["CL_rms"], St=p["St"] if a > 1e-3 else None, u_min_wake=float(d["U"][-1][(np.abs(d["y"]) < 0.13) & (d["x"] > 0.5), 0].min()))
for D in (100, 200, 500, 1000):
    for o in (["tutorial" if D == 1000 else "tut_D%d" % D] + (["tut_D500_long"] if D == 500 else []) + ["lustP_D%d" % D, "linP_D%d" % D, "linZgP_D%d" % D]): s["D%d OpenFOAM %s" % (D, o)] = regime(L("of", o))
    for v in PV:
        for e in ("", "_of_end60", "_of_end200"):
            n = "linP_D%d_%s%s" % (D, v, e)
            if has("pict", n): s["D%d PICT %s" % (D, v)] = regime(L("pict", n))
    n = "lustP_D%d_stock_of_lust" % D
    if has("pict", n): s["D%d PICT+LUST stock" % D] = regime(L("pict", n))
# 5 time step and grid
s = M["refinement_perturbed_start"] = {}
for k, n in [("of", a + b) for a in ("lustP", "linP", "linZgP") for b in ("_D1000", "_n1dt0.025", "_n1dt0.0125", "_n2")] + [("pict", "linP_%s_%s" % (a, b)) for a in ("D1000", "n1dt0.025", "n2") for b in ("stock_of_end200", "pred_of_end200", "stock", "pred", "stock_of_end150", "pred_of_end150")]:
    if has(k, n): d = L(k, n); T = min(200, d["th"][-1]); s[k + " " + n] = periodic(d, T - 60, T)
# 6 published case
s = M["published_porous_square_Da1e-3"] = dict(source="https://arxiv.org/pdf/2612.05499 Table 1", CD_Re40=dict(Kulkarni=1.825, Anirudh_Dhinakaran_2018=1.817), Re_c=dict(Kulkarni=42.84, Anirudh_Dhinakaran_2018="(41, 42]"))
for k, tag in (("of", "OpenFOAM"), ("pict", "PICT stock"), ("pict", "PICT pred")):
    sfx = "" if k == "of" else "_" + tag.split()[1]
    if has(k, "pub_Re40" + sfx) and has(k, "pub_Re46" + sfx):
        a, b = L(k, "pub_Re40" + sfx), L(k, "pub_Re46" + sfx); g = pub_growth(a), pub_growth(b); s[tag] = dict(CD_Re40=float(2*a["Fx"][-300:].mean()), CD_Re46=float(2*b["Fx"][-300:].mean()), sigma_Re40=g[0], sigma_Re46=g[1], Re_c_linear_interp=40 + 6*(-g[0])/(g[1] - g[0]))
        if k == "of" and has(k, "pub_Re40_n2"): s[tag]["CD_Re40_n2"] = float(2*L(k, "pub_Re40_n2")["Fx"][-300:].mean())
# 7 conservation
s = M["mass"] = {}
for o in ("tutorial", "linP_D1000", "tutorial_tight"): d = L("of", o); s["OpenFOAM " + o] = dict(max_abs_in_plus_out_over_in=float(np.abs((d["inFlux"] + d["outFlux"])/d["inFlux"]).max()))
for v in PV:
    n = "linP_D1000_%s_of_end200" % v
    if has("pict", n): d = L("pict", n); s["PICT " + v] = dict(boundary_flux_imbalance=float(np.abs(d["balance"][:, 0]).max()), max_div_of_interpolated_cell_velocity_times_cell_volume=float(np.abs(d["balance"][:, 1]).max()))
B.save_metrics(HERE + "/metrics.json", M)
def show(d, ind=0):
    for k, v in d.items():
        if isinstance(v, dict) and any(isinstance(x, dict) for x in v.values()): print(" "*ind + str(k)); show(v, ind + 2)
        else: print(" "*ind + str(k) + ": " + (" ".join("%s=%s" % (a, "%.4g" % b if isinstance(b, float) else b) for a, b in v.items()) if isinstance(v, dict) else str(v)))
show(M)
