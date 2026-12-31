import sys, os, glob, numpy as np; from stats import *
for k in sys.argv[1:]:
    for f in sorted(glob.glob("%s_npz/*.npz" % k)):
        n = os.path.basename(f)[:-4]
        if "tmp" in n: continue
        d = load(k, n); T = d["th"][-1]; t, s = signal(d); te, a = envelope(t, s); q = [float(a[(te > x - 15) & (te <= x)].max()) if ((te > x - 15) & (te <= x)).any() else 0 for x in np.arange(25, T + 1, 25 if T <= 100 else 50)]
        p = periodic(d, T - 60, T); g = growth(d, 1e-5, 0.03, 10)
        print("%-5s %-26s St %.4f CD %.4f CLrms %.4f v %.2e | sigma %+.4f St_lin %.4f | env " % (k, n, p["St"], p["CD"], p["CL_rms"], p["v_amp"], g["sigma"], g.get("St_lin", 0)), " ".join("%.1e" % x for x in q))
