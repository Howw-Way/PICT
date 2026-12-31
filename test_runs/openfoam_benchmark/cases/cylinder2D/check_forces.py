"""validate cyl.Forces against OpenFOAM's forceCoeffs on the OpenFOAM fields"""
import numpy as np, cyl as C, ofbench as B
c = B.Case("of/tutorial"); idx, _, _ = C.grids(c); f = C.Forces(c, idx)
d = np.loadtxt("of/tutorial/postProcessing/forceCoeffs1/0/coefficient.dat"); print(open("of/tutorial/postProcessing/forceCoeffs1/0/coefficient.dat").read().split("\n")[12])
for t, n in c.times()[1:]:
    U, p = c.field(n, "U"), c.field(n, "p"); q, v = f(U, p, split=True); r = d[np.argmin(abs(d[:, 0] - t))]
    if t in (10, 50, 100, 200): print(t, "Cd mine %.8f (p %.6f visc %.6f) forceCoeffs %.8f   Cl %.3e / %.3e   Cd with extrapolated wall p %.6f" % (q[0] + v[0], q[0], v[0], r[1], q[1] + v[1], r[4], f(U, p, extrapolate=True)[0]))
wU, wp = C.force_weights(c, idx); U, p = c.field("200", "U")[:, :2], c.field("200", "p"); print("weights", np.einsum("fcn,nc->f", wU, U) + wp[:2] @ p, f(U, p))
