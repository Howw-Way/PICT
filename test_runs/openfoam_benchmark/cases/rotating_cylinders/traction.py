"""Test of what makes OpenFOAM's wall-flux torques unbalanced: wall traction from OpenFOAM's cell fields with a Green-Gauss cell gradient, boundary gradient = cell gradient with the normal
part replaced by (U_w - U_c)/d (as OpenFOAM does), split into the Laplacian part nu n.grad(U) and the transpose part nu grad(U).n (explicit term div(nuEff dev2(T(grad U))))."""
from geom import *
def parts(D, U):
    c = D.c; nI = len(c.neighbour); o, n, S = c.owner, c.neighbour, c.face_areas; d0 = np.abs(np.einsum("ij,ij->i", S[:nI], c.face_centres[:nI] - c.centres[o[:nI]])); d1 = np.abs(np.einsum("ij,ij->i", S[:nI], c.centres[n] - c.face_centres[:nI]))
    w = (d1/(d0 + d1))[:, None]; Uf = U[o]*1.0; Uf[:nI] = w*U[o[:nI]] + (1 - w)*U[n]
    for p in ("innerWall", "outerWall"): s, k = c.patches[p]; Uf[s:s + k] = D.w[p][4]
    G = np.zeros((c.n_cells, 2, 2)); F = np.einsum("fi,fj->fij", S[:, :2], Uf); np.add.at(G, o, F); np.add.at(G, n, -F[:nI]); G /= c.volumes[:, None, None] # G[i, j] = d_i U_j
    r = {}
    for p in ("innerWall", "outerWall"):
        ow, x, a, d, Uw = D.w[p]; s, k = c.patches[p]; nn = S[s:s + k, :2]/a[:, None]; sn = (Uw - U[ow])/d[:, None]; g = G[ow]; g = g + np.einsum("fi,fj->fij", nn, sn - np.einsum("fi,fij->fj", nn, g))
        m = lambda t: float(((x[:, 0]*t[:, 1] - x[:, 1]*t[:, 0])*a).sum()*E.NU); r[p] = (m(np.einsum("fi,fij->fj", nn, g)), m(np.einsum("fj,fij->fi", nn, g)))
    return r
if __name__ == "__main__":
    for n, me in (("simple20", "simple20"), ("simple40", "simple40"), ("simple80", "simple80"), ("pimple40", "tutorial")):
        d = np.load("of_npz/%s.npz" % n); D = Diag(B.Case("of/" + me)); r = parts(D, d["U_end"]); (a, b), (e, f) = r["innerWall"], r["outerWall"]
        print("%-9s inner: laplacian %.3f + transpose %.3f = %.3f (forces %.3f)   outer: %.3f + %.3f = %.3f (forces %.3f)   exact +-%.3f, transpose exact inner %.3f outer 0" % (n, a, b, a + b, -d["momInner"][-1, 1], e, f, e + f, -d["momOuter"][-1, 1], E.TORQUE, 2*np.pi*100))
