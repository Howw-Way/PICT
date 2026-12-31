"""Metrics + plots + animations of the cavity set. NOGPU=1 ../../lib/py_pict.sh analyze.py [metrics|video <case>]"""
import sys, os, json, numpy as np
sys.path.insert(0, "../../lib"); import ofbench as B
CASES = {"cavity": (0.01, 0.005, 0.0, 0.5), "cavityFine": (0.01, 0.0025, 0.5, 0.7), "cavityGrade": (0.01, 0.0025, 0.5, 0.7), "cavityHighRe": (0.001, 0.005, 0.5, 2.0), "cavityClipped": (0.01, 0.005, 0.5, 0.6)}
MODES = ("stock", "predictor")
# Ghia, Ghia & Shin (1982), Re = 100, as in PICT's tests/validations.py; u column checked against https://gist.github.com/ivan-pi/3e9326d18a366ffe6a8e5bfda6353219
GY = np.array([0.0000, 0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813, 0.4531, 0.5000, 0.6172, 0.7344, 0.8516, 0.9531, 0.9609, 0.9688, 0.9766, 1.0000])
GU = np.array([0.00000, -0.03717, -0.04192, -0.04775, -0.06434, -0.10150, -0.15662, -0.21090, -0.20581, -0.13641, 0.00332, 0.23151, 0.68717, 0.73722, 0.78871, 0.84123, 1.00000])
GX = np.array([0.0000, 0.0625, 0.0703, 0.0781, 0.0938, 0.1563, 0.2266, 0.2344, 0.5000, 0.8047, 0.8594, 0.9063, 0.9453, 0.9531, 0.9609, 0.9688, 1.0000])
GV = np.array([0.00000, 0.09233, 0.10091, 0.10890, 0.12317, 0.16077, 0.17507, 0.17527, 0.05454, -0.24533, -0.22445, -0.16914, -0.10313, -0.08864, -0.07391, -0.05906, 0.00000])
def of_series(name):
    f = "of/%s.npz" % name
    if not os.path.exists(f):
        c = B.Case("of/tutorial/" + name); T = [t for t in c.times() if t[0] >= CASES[name][2] - 1e-9]
        np.savez_compressed(f, t=[t[0] for t in T], U=np.stack([c.field(n, "U")[:, :2] for _, n in T]), p=np.stack([c.field(n, "p") for _, n in T]))
    return np.load(f)
def profiles(U, n): # centre lines of an n x n uniform mesh incl. wall values, U [n*n,2]
    U = U.reshape(n, n, 2); s = np.concatenate([[0], (np.arange(n) + 0.5)/n, [1]]); k = n//2
    mid = (lambda a: 0.5*(a[k - 1] + a[k])) if n % 2 == 0 else (lambda a: a[k])
    return s, np.concatenate([[0], mid(U[..., 0].T), [1]]), np.concatenate([[0], mid(U[..., 1]), [0]])
def ghia(U, n):
    from scipy.interpolate import CubicSpline
    s, u, v = profiles(U, n); eu = CubicSpline(s, u)(GY)[1:-1] - GU[1:-1]; ev = CubicSpline(s, v)(GX)[1:-1] - GV[1:-1]
    return dict(rms_u=np.sqrt((eu**2).mean()), max_u=np.abs(eu).max(), rms_v=np.sqrt((ev**2).mean()), max_v=np.abs(ev).max())
def metrics():
    M = {}
    for name, (nu, dt, t0, t1) in CASES.items():
        c = B.Case("of/tutorial/" + name); o = of_series(name); m = M[name] = dict(Re=0.1/nu, cells=c.n_cells, dt=dt, t=[t0, t1])
        for mode in MODES:
            d = np.load("pict/%s_%s.npz" % (name, mode)); assert len(d["t"]) == len(o["t"]) and np.allclose(d["t"], o["t"], atol=1e-7), name
            top = c.centres[:, 1] > c.centres[:, 1].max() - 0.011; x = c.centres[:, 0]; corner = top & ((x < 0.011) | (x > 0.089))
            e = B.errors(d["U"][-1].T, o["U"][-1].T, c.volumes, scale=1.0); q = B.errors(d["U"][-1][~corner].T, o["U"][-1][~corner].T, c.volumes[~corner], scale=1.0)
            po, pp = [a - np.average(a, weights=c.volumes) for a in (o["p"][-1], d["p"][-1])]
            m[mode] = dict(U_l2=e["l2"], U_max=e["linf"], U_l2_no_lid_corners=q["l2"], U_max_no_lid_corners=q["linf"], p_rel_l2=B.errors(pp, po, c.volumes)["rel_l2"])
        if name == "cavityHighRe": m["ghia"] = {"OpenFOAM": ghia(o["U"][-1], 20), **{mode: ghia(np.load("pict/%s_%s.npz" % (name, mode))["U"][-1], 20) for mode in MODES}}
    t, a = [np.load("pict/cavity%s_predictor%s.npz" % ("", s))["U"][-1] for s in ("", "_tight")]; M["pressure_tol_check_max_dU"] = np.abs(t - a).max()
    B.save_metrics("metrics.json", M); print(json.dumps(json.load(open("metrics.json")), indent=1))
if __name__ == "__main__": metrics()
