from geom import *
for n, m in (("simple20", "simple20"), ("simple40", "simple40"), ("simple80", "simple80"), ("pimple40", "tutorial")):
    d = np.load("of_npz/%s.npz" % n); D = Diag(B.Case("of/" + m)); U = d["U_end"]; s = D.steady(U, d["p_end"]); S = (D.ut(U)*D.ur(U)*D.V).sum()
    print("%-10s torque in - out = %.4f   sum u_theta u_r V = %.4f   net radial-flow sum u_r V %.2e" % (n, s["torque_inner"] - s["torque_outer"], S, (D.ur(U)*D.V).sum()))
