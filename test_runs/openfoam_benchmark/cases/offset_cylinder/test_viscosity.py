"""How PICT applies a cell viscosity: Couette flow with a prescribed viscosity nu(y) = 1 + 9 y on [0,1], lid u = 1, periodic in x. Exact: u = ln(1 + 9y)/ln 10.
Hypotheses for the faces: interior = arithmetic mean of the two cells; wall = value of the wall CELL (no wall viscosity). Checked against the solution of exactly that discrete system."""
import oc, numpy as np, torch
import ofbench as B
def pict(n, stretch):
    y = np.linspace(0, 1, n + 1); y = y + stretch*np.sin(2*np.pi*y)/(2*np.pi); x = np.linspace(0, 0.5, 5); g = np.stack(np.meshgrid(x, y), 0)[None]
    yc = 0.5*(y[1:] + y[:-1]); nu = 1 + 9*yc; dom = B.pict_domain([g], 1.0); b = dom.getBlock(0)
    b.CloseBoundary("-y"); b.CloseBoundary("+y", torch.tensor([[1., 0.]], dtype=torch.float64, device="cuda"))
    b.setViscosity(torch.tensor(np.tile(nu[None, None, :, None], (1, 1, 1, 4)), device="cuda").contiguous()); dom.PrepareSolve()
    s = B.pict_sim(dom, 1e3, non_orthogonal=False, pressure_tol=1e-13, advection_tol=1e-14); B.advance(s, 20); u = B.to_np(b.velocity)[0, 0]; assert np.ptp(u, axis=1).max() < 1e-10; return y, yc, nu, u[:, 0]
def discrete(y, yc, nu, wall_exact): # face coefficient = 0.5*(nu_P/h_P + nu_N/h_N) as in the kernel (alpha = metric of the cell), wall 2 nu_P/h_P
    n = len(yc); h = np.diff(y); a = nu/h; f = 0.5*(a[1:] + a[:-1]); lo, hi = (2*1.0/h[0], 2*10.0/h[-1]) if wall_exact else (2*a[0], 2*a[-1])
    A = np.zeros((n, n)); r = np.zeros(n)
    for j in range(n):
        for k, c in ((j - 1, f[j - 1] if j else lo), (j + 1, f[j] if j < n - 1 else hi)):
            A[j, j] += c
            if 0 <= k < n: A[j, k] -= c
            elif k == n: r[j] += c
    return np.linalg.solve(A, r)
for st in (0.0, 0.5):
    for n in (10, 20, 40, 80):
        y, yc, nu, u = pict(n, st); ex = np.log(1 + 9*yc)/np.log(10)
        print("stretch %.1f n %2d  PICT vs exact max %.3e | PICT vs assumed discrete system %.1e | same system with exact wall viscosity vs exact %.3e" % (st, n, np.abs(u - ex).max(), np.abs(u - discrete(y, yc, nu, False)).max(), np.abs(discrete(y, yc, nu, True) - ex).max()), flush=True)
