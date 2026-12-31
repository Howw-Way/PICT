"""metrics.json: PICT vs OpenFOAM (tutorial 0-200 s cell by cell; developed shedding statistics) and both vs published values. Sections run if their data exist."""
import os, sys, json, glob, numpy as np, cyl as C, ofbench as B, data as L
c = B.Case("of/tutorial"); idx = C.index_blocks(); vol = c.volumes; X = c.centres[:, :2]/C.D; r = np.hypot(X[:, 0], X[:, 1]); no = np.load("mesh.npz")["nonortho"]; M = json.load(open("metrics.json")) if os.path.exists("metrics.json") else {}
ring = np.zeros(c.n_cells, bool); [ring.__setitem__(idx[k].ravel(), True) for k in ("Oleft", "Otop", "Oright", "Obot")]
xo = c.face_centres[slice(*[c.patches["outlet"][0], sum(c.patches["outlet"])])][:, 0].mean()/C.D
REG = {"all": np.ones(c.n_cells, bool), "O-grid (r < 1.19 D)": ring, "skewed cells (> 20 deg)": no > 20, "wake x = 1.5..5 D, |y| < 2 D": (X[:, 0] > 1.5) & (X[:, 0] < 5) & (abs(X[:, 1]) < 2), "last 1 D before outlet": X[:, 0] > xo - 1, "last 3 D": X[:, 0] > xo - 3, "without last 3 D": X[:, 0] <= xo - 3}
def dev(U, p, Uo, po):
    """velocity and pressure differences, volume-weighted rms / max, in U0 and U0^2 (p minus its volume mean), rms per region"""
    d = np.hypot(*(U - Uo).T)/C.U0; q = (p - np.average(p, weights=vol) - po + np.average(po, weights=vol))/C.U0**2; k = d.argmax(); rm = lambda e, m: float(np.sqrt((e[m]**2*vol[m]).sum()/vol[m].sum()))
    return dict(U_l2=rm(d, REG["all"]), U_max=float(d.max()), U_max_at_xD=X[k].tolist(), p_l2=rm(q, REG["all"]), p_max=float(abs(q).max()), U_l2_region={n: rm(d, m) for n, m in REG.items()}, U_max_region={n: float(d[m].max()) for n, m in REG.items()})

def tutorial():
    o = L.of_fields(c, "of/tutorial"); fo = L.of_forces("of/tutorial"); R = {}
    def add(name, t, U, p, f=None):
        e = {}
        for i, s in enumerate(t):
            j = np.argmin(abs(o["t"] - s)); assert abs(o["t"][j] - s) < 1e-3; e["%g" % s] = dev(U[i], p[i], o["U"][j], o["p"][j])
            if f is not None: a, b = np.argmin(abs(f["tf"] - s)), np.argmin(abs(fo["tf"] - s)); e["%g" % s].update(Cd=float(f["Cd"][a]), Cd_OF=float(fo["Cd"][b]))
        R[name] = e; print(name); [print("  t %5s  U l2 %.2e max %.2e at (%.2f %.2f)  p l2 %.2e  Cd %.5f OF %.5f | " % (k, v["U_l2"], v["U_max"], *v["U_max_at_xD"], v["p_l2"], v.get("Cd", 0), v.get("Cd_OF", 0)) + " ".join("%.1e" % x for x in v["U_l2_region"].values())) for k, v in e.items() if k in ("10", "50", "100", "150", "200")]
    print("regions:", list(REG))
    for v in ("stock", "predictor", "stock_hterm", "predictor_hterm", "stock_tol", "predictor_tol"):
        a, tag = (v.split("_") + [""])[:2]; tag = "_" + tag if tag else ""
        if glob.glob("pict/tutorial_%s%s/*.npz" % (a, tag)): z = L.pict("tutorial", a, tag); add("PICT " + v, z["t"], z["U"], z["p"], z); R["PICT " + v + " info"] = dict(steps=z["steps"], ms_per_step=1e3*z["wall"]/z["steps"], boundary_flux_imbalance=z["mass"]); print("   ", R["PICT " + v + " info"])
    for v in ("tight", "neumann"):
        if os.path.exists("of/%s/200" % v): z = L.of_fields(c, "of/" + v); add("OpenFOAM " + v, z["t"], z["U"], z["p"], L.of_forces("of/" + v))
    M["tutorial_vs_OpenFOAM"] = R

# Behr, Hastreiter, Mittal, Tezduyar (1995), Comput. Methods Appl. Mech. Engrg. 123, 309-316, tables 1-4: Re = 100, symmetry side walls at distance A (cylinder RADII, from the centre), inflow 16, outflow 45
BEHR = dict(url="https://home.iitk.ac.in/~smittal/publi_&_present/sm_journals/inco_flow_past.pdf", A=[9.0, 12.5, 16.0, 24.0, 32.0],
    Cl_amp=[[0.3946, 0.3794, 0.3743, 0.3709, 0.3706], [0.3880, 0.3739, 0.3692, 0.3666, 0.3659]], Cd=[[1.4552, 1.4023, 1.3836, 1.3721, 1.3698], [1.4732, 1.4214, 1.4030, 1.3917, 1.3894]],
    St=[[0.1711, 0.1658, 0.1641, 0.1624, 0.1624], [0.1739, 0.1690, 0.1672, 0.1661, 0.1661]])

def growth(f, t0, t1):
    """exponential growth rate of the Cl half amplitude [U0/D] and St between t0 and t1 (least squares through the extrema)"""
    m = (f["tf"] >= t0) & (f["tf"] <= t1); t, y = f["tf"][m], f["Cl"][m]; k = np.nonzero((y[1:-1] - y[:-2])*(y[2:] - y[1:-1]) <= 0)[0] + 1; k = k[np.r_[True, np.diff(t[k]) > 5]]
    a = 0.5*abs(np.diff(y[k])); tm = 0.5*(t[k][1:] + t[k][:-1]); g = np.polyfit(tm, np.log(a), 1); T = 2*np.polyfit(np.arange(len(k)), t[k], 1)[0]; return dict(growth_rate_D_over_U0=float(g[0]*C.D/C.U0), St=float(C.D/C.U0/T), extrema=len(k))

def extension():
    R = {}; W = json.load(open("window.json")); a, b = W["stats"]; g0, g1 = W["growth"]
    runs = {"OpenFOAM": L.of_forces("of/extension")}
    for v in ("stock", "predictor"):
        if glob.glob("pict/extension_%s/???????.npz" % v): runs["PICT " + v] = L.pict("extension", v, fields=False)
    for n, f in runs.items():
        e = L.periodic(f, a, min(b, f["tf"][-1])); e["linear_growth"] = growth(f, g0, g1); R[n] = e
        if n != "OpenFOAM":
            q = dict(f); q["Cd"], q["Cl"] = f["F"][:, 0] + f["F"][:, 4], f["F"][:, 1] + f["F"][:, 5]; e["with_extrapolated_wall_pressure"] = {k: x for k, x in L.periodic(q, a, min(b, f["tf"][-1])).items() if k in ("Cd", "Cl_amp", "St")}; e["ms_per_step"] = 1e3*f["wall"]/f["steps"]; e["boundary_flux_imbalance"] = f["mass"]
        print("%-16s periods %.2f  St %.5f (+-%.1e s)  Cd %.5f +- %.5f  Cl amp %.5f (drift %.1e) mean %.1e | growth %.4f St_lin %.4f" % (n, e["n_periods"], e["St"], e["period_std"], e["Cd"], e["Cd_amp"], e["Cl_amp"], e["Cl_amp_drift"], e["Cl_mean"], e["linear_growth"]["growth_rate_D_over_U0"], e["linear_growth"]["St"]))
    x = 1/np.array(BEHR["A"])**2; ref = {}
    for k in ("Cd", "Cl_amp", "St"): ref[k] = [float(np.interp(1/10.0**2, x[::-1], np.array(y)[::-1])) for y in BEHR[k]] # A = 10 radii in the tutorial: linear in 1/A^2 between A = 9 and 12.5
    M["published"] = dict(BEHR=BEHR, interpolated_to_A10=ref, note="inflow 16 and outflow 45 radii there, 10.1 and 18.7 radii in the tutorial"); print("Behr et al. interpolated to A = 10 R:", ref)
    M["extension_statistics"] = R; M["extension_window_s"] = W

if __name__ == "__main__":
    for n in sys.argv[1:] or ["tutorial"]: globals()[n]()
    B.save_metrics("metrics.json", M)
