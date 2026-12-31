"""rotating_cylinders_compare.mp4 (STOCK PICT) and rotating_cylinders_compare_predictor.mp4 (predictor variant), same colour scales: azimuthal velocity of the start-up from rest,
OpenFOAM = pimpleFoam extension (transient, rotating wall), PICT = same mesh and dt. The dots are material tracers on four initially radial lines, moved with each solver's own velocity field.
usage: render.py [difference colour limit]"""
import sys; from geom import *
c = B.Case("of/tutorial"); D = Diag(c); of = dict(np.load("of_npz/pimple40.npz")); LIM = float(sys.argv[1]) if len(sys.argv) > 1 else 3.0
wi, wo = D.w["innerWall"][1], D.w["outerWall"][1]; x = np.concatenate([c.centres[:, 0], wi[:, 0]*1.0002, wo[:, 0]]); y = np.concatenate([c.centres[:, 1], wi[:, 1]*1.0002, wo[:, 1]])
R = B.Raster(x, y, (-2.04, 2.04), (-2.04, 2.04), 520, mask=lambda a, b: (np.hypot(a, b) < 1) | (np.hypot(a, b) > 1.9985))
rc = np.unique(np.round(D.r, 6)); ring_ = np.searchsorted(rc, np.round(D.r, 6)); assert len(rc) == 40
def tracers(d, t): # angle of tracers at radii q on 4 lines, theta' = u_theta(r, t)/r, trapezoidal in time on the recorded fields
    q = np.linspace(1.012, 1.985, 60); w = []
    for U in d["U"][:len(t)]: m = np.bincount(ring_, D.ut(U.astype(float)))/np.bincount(ring_); w.append(np.interp(q, np.r_[1, rc, 2], np.r_[100, m, 0])/q)
    w = np.array(w); w[0] = 0; return q, np.concatenate([np.zeros((1, len(q))), np.cumsum(0.5*(w[1:] + w[:-1])*np.diff(t)[:, None], 0)])
def video(path, name):
    pi = dict(np.load("pict/%s.npz" % name)); n = int(np.sum(of["t"] <= 0.4 + 1e-9)); t = of["t"][:n]; assert np.allclose(pi["t"][:n], t, atol=1e-9)
    f = lambda d: [np.concatenate([D.ut(U.astype(float)), np.full(len(wi), 100.0 if k else 0.0), np.zeros(len(wo))]) for k, U in enumerate(d["U"][:n])]
    A, P = f(of), f(pi); tr = [tracers(of, t), tracers(pi, t)]; art = []; print(path, "max difference per frame: median %.3g max %.3g" % (np.median([np.abs(a - b).max() for a, b in zip(A, P)]), max(np.abs(a - b).max() for a, b in zip(A, P))))
    def fn(i, axes):
        for a in art: a.remove()
        art.clear()
        for ax, (q, th) in zip(axes, tr):
            for k in range(4): z = th[i] + k*np.pi/2; art.append(ax.plot(q*np.cos(z), q*np.sin(z), ".", color="#ffffff" if k else "#f47230", ms=3.2, mec="#191919", mew=0.25)[0])
    def outline(ax):
        a = np.linspace(0, 2*np.pi, 361); ax.set_facecolor("#ffffff"); ax.fill(np.cos(a), np.sin(a), color="#d9d9d6"); ax.plot(np.cos(a), np.sin(a), color="#666666", lw=1); ax.plot(2*np.cos(a), 2*np.sin(a), color="#666666", lw=1)
    B.compare_video(path, R, A, P, t, B.cmaps()["seq"], 0, 100, LIM, "azimuthal velocity", "m/s", time_label="t = %.3f s", outline=outline, frame_fn=fn)
if __name__ == "__main__":
    video("rotating_cylinders_compare.mp4", "s40"); video("rotating_cylinders_compare_predictor.mp4", "p40")
