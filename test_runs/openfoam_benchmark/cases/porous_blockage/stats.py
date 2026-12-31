"""shared analysis functions (numpy only)"""
import numpy as np, os
HERE = os.path.dirname(os.path.abspath(__file__))
def load(kind, name): return dict(np.load("%s/%s_npz/%s.npz" % (HERE, kind, name)))
def signal(d): # antisymmetric part of v at (3.0625, +-0.0625): zero for a symmetric flow
    n = min(len(d["th"]), len(d["probeU"])); return d["th"][:n], 0.5*(d["probeU"][:n, 2, 1] + d["probeU"][:n, 3, 1])
def crossings(t, y): # upward zero crossings, linear interpolation
    i = np.nonzero((y[:-1] < 0) & (y[1:] >= 0))[0]; return t[i] - y[i]*(t[i + 1] - t[i])/(y[i + 1] - y[i])
def envelope(t, y): # local extrema of |y|
    a = np.abs(y); i = np.nonzero((a[1:-1] > a[:-2]) & (a[1:-1] >= a[2:]))[0] + 1; i = i[a[i] > 0.3*np.array([a[max(0, k - 200):k + 200].max() for k in i])] if len(i) else i # drop small ripples between the real extrema
    return t[i], a[i]
def periodic(d, t0, t1):
    """statistics over an integer number of periods within [t0, t1]"""
    t, s = signal(d); w = (t >= t0) & (t <= t1); c = crossings(t[w], s[w] - s[w].mean()); n = len(c) - 1
    if n < 2: return dict(St=float("nan"), n=n, CD=float(2*d["Fx"][w].mean()), CL_rms=float(2*d["Fy"][w].std()), v_amp=float(np.ptp(s[w])/2))
    T = (c[-1] - c[0])/n; W = (d["th"] >= c[0]) & (d["th"] < c[-1]); X, Y = d["Fx"][W], d["Fy"][W]
    return dict(St=float(1/T), T=float(T), T_spread=float(np.diff(c).std()), n=n, CD=float(2*X.mean()), CD_rms=float(2*X.std()), CL_rms=float(2*np.sqrt(np.mean((Y - Y.mean())**2))), v_amp=float(np.abs(s[w]).max()), t0=float(c[0]), t1=float(c[-1]))
def growth(d, lo, hi, t0=0.0):
    """exponential growth rate and frequency of the antisymmetric mode from the extrema of the probe signal with lo < amplitude < hi (first passage), t > t0"""
    t, s = signal(d); te, a = envelope(t, s); m = te > t0; te, a = te[m], a[m]; j = np.nonzero(a > hi)[0]; k = j[0] if len(j) else len(a); te, a = te[:k], a[:k]
    b = np.nonzero(a < lo)[0]; k = b[-1] + 1 if len(b) else 0; te, a = te[k:], a[k:]
    if len(te) < 4: return dict(sigma=float("nan"), n=len(te))
    p = np.polyfit(te, np.log(a), 1); return dict(sigma=float(p[0]), St_lin=float(0.5/np.mean(np.diff(te))), n=len(te), t=(float(te[0]), float(te[-1])))
def meanrms(d, t0, t1): # time mean and rms fluctuation of the fields over [t0, t1]
    m = (d["t"] >= t0) & (d["t"] <= t1); U = d["U"][m].astype(float); return U.mean(0), U.std(0)
def profiles(d, xs, t0, t1, n=1):
    m, s = meanrms(d, t0, t1); ny, nx = 32*n, 64*n; x, y = d["x"][:nx], d["y"].reshape(ny, nx)[:, 0]; o = {"y": y}
    for X in xs: # linear interpolation between the two neighbouring cell columns
        i = np.searchsorted(x, X) - 1; w = (X - x[i])/(x[i + 1] - x[i]); f = lambda a: (1 - w)*a.reshape(ny, nx, 2)[:, i] + w*a.reshape(ny, nx, 2)[:, i + 1]; o[X] = np.concatenate([f(m), f(s)], 1)
    return o
def pub_growth(a): # latest growth rate from the envelope, t > 90
    t, y = signal(a); te, e = envelope(t, y); m = te > 90; return float(np.polyfit(te[m], np.log(e[m]), 1)[0])
