"""planar_poiseuille_compare.mp4: the evolving profile u(y) of OpenFOAM, PICT and the exact solution (the 2D field is x-invariant, a map of it shows nothing more), PICT stock (predictor
variant identical to round-off, so no second video). Left: tutorial domain with the profiles over the start-up (t = 0..2 s, tutorial). Right: difference to the exact solution."""
import sys, numpy as np
sys.path.insert(0, "../../lib"); import ofbench as B, exact as E
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
of, full, half = (np.load(f) for f in ("of_npz/tutorial.npz", "pict/full_stock.npz", "pict/half_stock.npz")); y = of["y"]; t = of["t"]; yy = np.linspace(0, 1, 201)
W, H = 1280, 720; fig = plt.figure(figsize=(W/100, H/100), dpi=100, facecolor=B.BG)
a = fig.add_axes([0.065, 0.11, 0.53, 0.81]); b = fig.add_axes([0.68, 0.11, 0.295, 0.81])
for x in (a, b): B.style(x); x.set_ylim(0, 1)
a.set(xlim=(0, 10), xlabel="u [m/s]", ylabel="y [m]   (wall at 0, centreline at 1)"); b.set(xlabel="u - exact [m/s]", ylabel="y [m]", xlim=(-0.5, 0.05))
a.set_title("Start-up of plane Poiseuille flow", fontsize=13, loc="left", color=B.INK); b.set_title("Difference to the exact solution", fontsize=11, loc="left", color=B.INK)
le, = a.plot([], [], "-", color=B.C_REF, lw=1.6, label="exact series"); lo, = a.plot([], [], "o", ms=7, mfc="none", mew=1.6, color=B.C_OF, label="OpenFOAM")
lp, = a.plot([], [], "x", ms=6, mew=1.8, color=B.C_PICT, label="PICT stock (mirrored channel)"); lh, = a.plot([], [], "--", lw=1.6, color=B.C_PICT, label="PICT stock (lagged symmetry condition)")
a.legend(frameon=False, fontsize=11, loc="lower right"); b.axvline(0, color=B.C_REF, lw=1)
do, = b.plot([], [], "o", ms=5, mfc="none", mew=1.3, color=B.C_OF); dp, = b.plot([], [], "x", ms=5, mew=1.5, color=B.C_PICT); dh, = b.plot([], [], "--", lw=1.6, color=B.C_PICT)
txt = fig.text(0.595, 0.928, "", fontsize=13, color=B.INK, ha="right")
with B.Video("planar_poiseuille_compare.mp4", fig, 25) as v:
    for i in list(range(0, len(t), 2)) + [len(t) - 1]*25:
        ex = E.u_exact(y, t[i], n=60) if i else 0*y; le.set_data(E.u_exact(yy, t[i], n=60) if i else 0*yy, yy); lo.set_data(of["u"][i], y); lp.set_data(full["u"][i], y); lh.set_data(half["u"][i], y)
        do.set_data(of["u"][i] - ex, y); dp.set_data(full["u"][i] - ex, y); dh.set_data(half["u"][i] - ex, y); txt.set_text("t = %.2f s" % t[i]); v.frame()
