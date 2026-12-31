from common import *
U = read_field("of/tutorial_asshipped/0/U"); c = B.Case("of/tutorial_asshipped"); x, y, z = centres(16)
print("cell order ok", np.abs(np.stack([x, y, z], -1).reshape(-1, 3) - c.centres).max())
print("k", tke(U), "x3 =", 3*tke(U), "umax", np.abs(U).max(), "mean", U.mean((1, 2, 3)))
s, f = project(U); print("compressive energy fraction of the boxTurb field", f)
print("same with x and z swapped (Kmesh order: x slowest)", project(np.stack([U[2], U[1], U[0]]))[1], project(np.moveaxis(U, (1, 2, 3), (3, 2, 1)))[1])
print("spectrum", spectrum(U)[1][:6]); print("solenoidal part k", tke(s), "k(0.025) ", tke(read_field("of/tutorial_asshipped/0.25/U")))
U = read_field("of/tutorial_asshipped/10/U"); print("t=10: k", tke(U), "spec", spectrum(U)[1][:8], "div frac", project(U)[1], "mean", U.mean((1, 2, 3)), "umax", np.abs(U).max(), "enstrophy", enstrophy(U), read_field("of/tutorial_asshipped/10/enstrophy").mean())
