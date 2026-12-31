"""loaders of the OpenFOAM and PICT results (cylinder2D)"""
import glob, os, numpy as np, cyl as C, ofbench as B

def pict(phase, variant, tag="", fields=True):
    fs = sorted(glob.glob("pict/%s_%s%s/???????.npz" % (phase, variant, tag))); assert fs, (phase, variant, tag)
    zs = [np.load(f) for f in fs]; r = {k: np.concatenate([z[k] for z in zs]) for k in ("t", "tf", "F")}
    if fields:
        for k in ("U", "p"): r[k] = np.concatenate([z[k] for z in zs if len(z["t"])])
    r["Cd"], r["Cl"] = r["F"][:, 0] + r["F"][:, 2], r["F"][:, 1] + r["F"][:, 3]; r["wall"] = sum(float(z["wall"]) for z in zs); r["mass"] = max(float(z["mass"]) for z in zs); r["steps"] = int(zs[-1]["step"]); return r

def of_forces(d):
    a = [np.loadtxt(f) for f in sorted(glob.glob(d + "/postProcessing/forceCoeffs1/*/coefficient.dat"), key=lambda f: float(f.split("/")[-2]))]
    a = np.concatenate(a); return dict(tf=a[:, 0], Cd=a[:, 1], Cl=a[:, 4])

def of_frames():
    zs = [np.load(f) for f in sorted(glob.glob("of/frames_*.npz"), key=lambda f: float(f.split("_")[-1][:-4]))]
    return {k: np.concatenate([z[k] for z in zs]) for k in ("t", "U", "p")}

def of_fields(case, d):
    """U [nt,n,2], p of all time directories > 0"""
    k = B.Case.__new__(B.Case); k.path = d; k.n_cells = case.n_cells; ts = k.times()[1:]
    return dict(t=np.array([t for t, _ in ts]), U=np.array([k.field(n, "U")[:, :2] for _, n in ts]), p=np.array([k.field(n, "p") for _, n in ts]))

def crossings(t, y):
    """times of upward zero crossings (linear interpolation)"""
    i = np.nonzero((y[:-1] < 0) & (y[1:] >= 0))[0]; return t[i] - y[i]*(t[i + 1] - t[i])/(y[i + 1] - y[i])

def periodic(f, t0, t1):
    """statistics over the integer number of periods inside [t0, t1]"""
    m = (f["tf"] >= t0) & (f["tf"] <= t1); t, cd, cl = f["tf"][m], f["Cd"][m], f["Cl"][m]; z = crossings(t, cl - 0.5*(cl.max() + cl.min())); T = np.diff(z); s = (t >= z[0]) & (t < z[-1])
    a = [0.5*np.ptp(cl[(t >= p) & (t < q)]) for p, q in zip(z[:-1], z[1:])]
    return dict(n_periods=len(T), t0=z[0], t1=z[-1], period=T.mean(), period_std=T.std(), St=C.D/C.U0/T.mean(), Cd=cd[s].mean(), Cd_amp=0.5*np.ptp(cd[s]), Cl_mean=cl[s].mean(), Cl_amp=float(np.mean(a)), Cl_amp_drift=float(a[-1] - a[0]), Cl_rms=cl[s].std())
