"""metrics.json and rotating_cylinders_validation.png: OpenFOAM and PICT against the exact steady (Taylor) and start-up (Bessel series) solutions and each other."""
import os, glob, json; from geom import *; import model1d as M1
MESH = {20: "of/simple20", 40: "of/tutorial", 80: "of/simple80"}; DG = {n: Diag(B.Case(m)) for n, m in MESH.items()}
OF = {f[7:-4]: dict(np.load(f)) for f in sorted(glob.glob("of_npz/*.npz"))}; PI = {f[5:-4]: dict(np.load(f)) for f in sorted(glob.glob("pict/*.npz")) if "ckpt" not in f}
nof = lambda d: {1600: 20, 6400: 40, 25600: 80}[len(d["p_end"])]
M = dict(exact=dict(A=E.A, B=E.B, torque_per_length=E.TORQUE, checks=E.check()))
def steady(d): return DG[nof(d)].steady(d["U_end"], d["p_end"])
M["steady_openfoam"] = {k: dict(steady(d), forces_FO_inner=float(-d["momInner"][-1, 1]), forces_FO_outer=float(d["momOuter"][-1, 1]), end=float(d["t"][-1])) for k, d in OF.items() if k != "pimple40_dt2"}
STEADY = [k for k, d in PI.items() if d["t"][-1] > 0.65]; M["steady_pict"] = {k: dict(steady(PI[k]), last_change=float(PI[k]["last_change"]), dt=float(PI[k]["dt"]), end=float(PI[k]["t"][-1])) for k in STEADY}
for D in (M["steady_openfoam"], M["steady_pict"]):
    for k, r in D.items(): d = OF[k] if k in OF else PI[k]; g = DG[nof(d)]; r["sum_uth_ur_V_over_torque"] = float((g.ut(d["U_end"])*g.ur(d["U_end"])*g.V).sum()/E.TORQUE)
for k, r in M["steady_openfoam"].items(): r["forces_FO_inner_err"], r["forces_FO_outer_err"] = r["forces_FO_inner"]/E.TORQUE - 1, r["forces_FO_outer"]/E.TORQUE - 1
M["note_torque"] = "torque_* = wall flux nu (U_w - U_c)/d with the exact rigid-rotation part: the momentum flux PICT uses. OpenFOAM's own traction also has the explicit transpose term, evaluated with cell gradients (traction.py): its consistent torque is forces_FO_*"
def diff(a, b): g = DG[nof(a)]; w = g.V/g.V.sum(); du = a["U_end"] - b["U_end"]; dp = g.pm(a["p_end"]) - g.pm(b["p_end"]); return dict(u_l2=float(np.sqrt((w*(du**2).sum(1)).sum())/100), u_max=float(np.sqrt((du**2).sum(1)).max()/100), p_l2=float(np.sqrt((w*dp**2).sum())/np.sqrt((w*g.pm(E.p_steady(g.r))**2).sum())))
M["steady_pict_vs_openfoam"] = {"%s vs %s" % (a, b): diff(PI[a], OF[b]) for a in STEADY for b in OF if nof(PI[a]) == nof(OF[b]) and b != "pimple40_dt2"}
M["radial_1d_replica_torque_error"] = {str(n): {s: dict(inner=float(x[2]/E.TORQUE - 1), outer=float(x[3]/E.TORQUE - 1), u_max=float(np.abs(x[1] - E.u_steady(x[0])).max()/100)) for s in ("of", "pict") for x in [M1.steady(np.unique(np.round(np.hypot(*DG[n].c.points[:, :2].T), 9)), s)]} for n in MESH}
# transient against the Bessel series
TT = (0.004, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5); T = {}
def at(d, t): i = int(np.argmin(np.abs(d["t"] - t))); return (d["U"][i], d["p"][i]) if abs(d["t"][i] - t) < 1e-6 else None
for k, d in list(OF.items()) + list(PI.items()):
    if k.startswith("simple") or k == "tutorial" or k.startswith("chk") or np.abs(d["U"][0]).max() > 0: continue
    g = DG[nof(d)]; w = g.V/g.V.sum(); T[k] = {}
    for t in TT:
        if at(d, t) is None: continue
        U, p = at(d, t); e = g.ut(U) - E.u_exact(g.r, t); ti, to = g.torque(U, "innerWall"), g.torque(U, "outerWall"); xi, xo = E.torque_exact(1., t), E.torque_exact(2., t)
        T[k]["t=%g" % t] = dict(u_l2=float(np.sqrt((w*e**2).sum())/100), u_max=float(np.abs(e).max()/100), torque_inner=float(ti), torque_outer=float(to), torque_inner_exact=float(-xi), torque_outer_exact=float(-xo))
M["transient_vs_exact"] = T
M["transient_pict_vs_openfoam"] = {k: {"t=%g" % t: float(np.sqrt((DG[40].V*((at(PI[k], t)[0] - at(OF["pimple40"], t)[0])**2).sum(1)).sum()/DG[40].V.sum())/100) for t in TT if at(PI[k], t) is not None and at(OF["pimple40"], t) is not None} for k in T if k in PI and nof(PI[k]) == 40}
def cmp(a, b): i = [int(np.argmin(np.abs(PI[b]["t"] - t))) for t in PI[a]["t"]]; return dict(U=float(np.abs(PI[a]["U"] - PI[b]["U"][i]).max()), p=float(np.abs(DG[nof(PI[a])].pm(PI[a]["p"][1:].astype(float)) - DG[nof(PI[a])].pm(PI[b]["p"][i][1:].astype(float))).max()), t_end=float(PI[a]["t"][-1]))
M["checks_max_abs_diff"] = {"%s vs %s" % (a, b): cmp(a, b) for a, b in (("chk_p40", "chk_p40_tight"), ("chk_p40", "chk_p40_ring"), ("chk_p40", "chk_p40_restart"), ("chk_p40", "p40")) if a in PI and b in PI}
# angular momentum budget of the transient: dL/dt = torque_in - torque_out, integrated over the run (every recorded step, trapezoidal)
for k in ("p40", "s40"):
    if k in PI: q = PI[k]["torque"]; s = q[:, 0] <= 0.5 + 1e-9; M.setdefault("angular_momentum_L_t0.5", {})[k] = dict(L=float(q[s][-1, 3]), exact=float((DG[40].r*E.u_exact(DG[40].r, 0.5)*DG[40].V).sum()))
B.save_metrics("metrics.json", M)
if __name__ == "__main__":
    f = lambda r, ks: " ".join("%s %.2e" % (k, r[k]) for k in ks); ks = ("u_l2", "u_max", "ur_max", "p_l2", "p_max", "torque_inner_err", "torque_outer_err", "torque_imbalance", "sum_uth_ur_V_over_torque"); fo = lambda r: " FO %.2e %.2e" % (r["forces_FO_inner_err"], r["forces_FO_outer_err"]) if "forces_FO_inner" in r else ""
    for D in ("steady_openfoam", "steady_pict"):
        print(D); [print("  %-16s end %-6g %s" % (k, r["end"], f(r, ks) + fo(r))) for k, r in M[D].items()]
    for k in ("steady_pict_vs_openfoam", "radial_1d_replica_torque_error", "transient_pict_vs_openfoam", "checks_max_abs_diff", "angular_momentum_L_t0.5"): print(k, json.dumps(M.get(k), indent=1))
    print("transient l2"); [print("  %-16s" % k, " ".join("%s:%.2e" % (t, r["u_l2"]) for t, r in d.items())) for k, d in T.items()]
