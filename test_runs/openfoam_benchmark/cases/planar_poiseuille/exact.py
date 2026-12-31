"""Exact solution of the tutorial's Newtonian start-up problem  u_t = K + nu u_yy, 0 < y < h, u(0,t) = 0 (wall), u_y(h,t) = 0 (symmetryPlane), u(y,0) = 0.
With e = h - y (distance from the centreline) and lam_k = (2k-1) pi/(2h):
  u = K/(2 nu) (h^2 - e^2) + sum_k (-1)^k 16 K h^2/(nu pi^3 (2k-1)^3) cos(lam_k e) exp(-nu lam_k^2 t)
(= Waters & King with E -> 0, the series in the tutorial's WatersKing.C: UInf 48/pi^3 = 16 K h^2/(nu pi^3))."""
import numpy as np
K, NU, H = 5.0, 0.1, 1.0
def u_exact(y, t, n=400, K=K, nu=NU, h=H):
    y, t = np.broadcast_arrays(np.asarray(y, float), np.asarray(t, float)); e = h - y; u = K/(2*nu)*(h*h - e*e)
    for k in range(n, 0, -1):
        m = 2*k - 1; l = m*np.pi/(2*h); u = u + (-1)**k*16*K*h*h/(nu*np.pi**3*m**3)*np.cos(l*e)*np.exp(-nu*l*l*t)
    return u
def u_mean(yf, t, **kw):
    """cell averages between face positions yf by 8-point Gauss quadrature"""
    x, w = np.polynomial.legendre.leggauss(8); a, b = yf[:-1], yf[1:]
    return sum(wi/2*u_exact(a + (b - a)*(xi + 1)/2, t, **kw) for xi, wi in zip(x, w))
def check():
    """max residuals of PDE, initial and boundary conditions, and distance to an independent spectral-in-y (Chebyshev), matrix-exponential solution"""
    from scipy.linalg import expm
    y = np.linspace(0.02, 0.98, 97); r = {}; h, d = 2e-3, 1e-4
    for t in (0.05, 0.5, 2.0):
        ut = (u_exact(y, t + d) - u_exact(y, t - d))/(2*d)
        uyy = (-u_exact(y + 2*h, t) + 16*u_exact(y + h, t) - 30*u_exact(y, t) + 16*u_exact(y - h, t) - u_exact(y - 2*h, t))/(12*h*h)
        r["pde_residual_rel_to_K_t%g" % t] = float(np.abs(ut - K - NU*uyy).max()/K)
    r["initial_condition_max"] = float(np.abs(u_exact(np.linspace(0, 1, 201), 0.0, n=4000)).max())
    r["wall_value_max"] = float(max(abs(u_exact(0.0, t)) for t in (0.05, 0.5, 2.0)))
    r["centreline_slope_max"] = float(max(abs((u_exact(1 + 1e-4, t) - u_exact(1 - 1e-4, t))/2e-4) for t in (0.05, 0.5, 2.0)))
    N = 48; j = np.arange(N + 1); x = np.cos(np.pi*j/N); c = np.r_[2, np.ones(N - 1), 2]*(-1.0)**j; X = np.tile(x, (N + 1, 1)).T
    D = np.outer(c, 1/c)/((X - X.T) + np.eye(N + 1)); D -= np.diag(D.sum(1)); D *= 2; yy = (x + 1)/2 # y = 1 at index 0, y = 0 at index N
    D2 = D @ D; I = slice(1, N) # eliminate u_N = 0 and u_0 from D[0] u = 0
    e0 = -D[0, 1:N]/D[0, 0]; A = NU*(D2[I, I] + np.outer(D2[I, 0], e0))
    for t in (0.5, 2.0):
        us = np.linalg.solve(A, (expm(A*t) - np.eye(N - 1)) @ np.full(N - 1, K)); r["max_diff_to_chebyshev_expm_t%g" % t] = float(np.abs(us - u_exact(yy[I], t)).max())
    return r
if __name__ == "__main__":
    for k, v in check().items(): print("%-40s %.2e" % (k, v))
    print("u(centreline, 2 s) = %.10f, steady centreline %.4f" % (u_exact(1.0, 2.0), K/(2*NU)))
