import oc, numpy as np
m = oc.Mesh("of/tutorial"); c = m.c; con, bnd = oc.connections(m.grids)
print(len(con), "connections", {p: sum(v == p for v in bnd.values()) for p in set(bnd.values())})
print("patches", c.patches, "bdc", m.bdc.min(), m.bdc.max())
d = np.load("data/of_tutorial.npz"); t, U, p, nu, phi = (d[k] for k in ("t", "U", "p", "nu", "phi"))
for k in (1, 5, 50, 400, 799):
    g, gb = m.gradU(U[k-1], m.bvel(U[k-1])); e = oc.cross(m.strain(g)) - nu[k]; print("t %.4f nu(OF) - my cross(strain(U_prev)): max abs %.2e  nu range %.3f %.3f" % (t[k], np.abs(e).max(), nu[k].min(), nu[k].max()))
Fx = []
for k in range(0, 800, 1):
    Ub = m.bvel(U[k]); a, b = m.forces(U[k], p[k], Ub, oc.cross); Fx.append([*a, *b])
Fx = np.array(Fx); np.set_printoptions(precision=5, suppress=True, linewidth=150)
for k in (0, 1, 3, 7, 19, 39, 79, 159, 239, 399, 599, 798, 799):
    print("t %.4f umax %.4f p %.2f %.2f  Fp %s Fv %s  dU/dt rms %.2e" % (t[k], np.hypot(*U[k].T).max(), p[k].min(), p[k].max(), Fx[k, :2], Fx[k, 2:], np.sqrt(((U[k] - U[max(k-1, 0)])**2).sum(1).mean())/0.0025))
# non-orthogonality of internal faces
nI = m.nI; dv = c.centres[c.neighbour] - c.centres[c.owner[:nI]]; ca = np.einsum("ij,ij->i", dv, c.face_areas[:nI])/np.linalg.norm(dv, axis=1)/np.linalg.norm(c.face_areas[:nI], axis=1); a = np.degrees(np.arccos(np.clip(ca, -1, 1)))
print("non-orthogonality mean %.1f max %.1f deg" % (a.mean(), a.max())); print("grad check linear/quadratic")
C = c.centres; bC = c.face_centres[m.bf]
g = m.grad(2*C[:, 0] - 3*C[:, 1], 2*bC[:, 0] - 3*bC[:, 1]); print(" linear: max err", np.abs(g - [2, -3]).max(), "rms", np.sqrt(((g - [2, -3])**2).mean()))
q = lambda X: X[:, 0]**2 + X[:, 0]*X[:, 1]; ex = np.stack([2*C[:, 0] + C[:, 1], C[:, 0]], 1); g = m.grad(q(C), q(bC)); print(" quadratic: max err", np.abs(g - ex).max(), "rms", np.sqrt(((g - ex)**2).mean()), "of rms", np.sqrt((ex**2).mean()))
