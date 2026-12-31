from geom import *; import json, model1d as M1
for n, m in (("tutorial", "tutorial"), ("simple20", "simple20"), ("simple40", "simple40"), ("simple80", "simple80"), ("pimple40", "tutorial"), ("pimple40_linear", "tutorial")):
    d = np.load("of_npz/%s.npz" % n); D = Diag(B.Case("of/" + m)); s = D.steady(d["U_end"], d["p_end"]); print("%-16s" % n, " ".join("%s %.3e" % (k, v) if "torque_" not in k or "err" in k or "imb" in k else "" for k, v in s.items()), "forces FO: in %.3f out %.3f" % (d["momInner"][-1, 1], d["momOuter"][-1, 1]))
    if m == n:
        rf = np.unique(np.round(np.hypot(*D.c.points[:, :2].T), 9)); print("   radial faces", len(rf), end="")
        for sp in ("of", "pict"): r, u, ti, to = M1.steady(rf, sp); print("  1D %s: max err %.2e torque err in %.2e out %.2e" % (sp, np.abs(u - E.u_steady(r)).max()/100, ti/E.TORQUE - 1, to/E.TORQUE - 1), end="")
        print()
