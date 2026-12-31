"""1D replicas of the two discretisations of u_t = K + nu u_yy on the tutorial's y mesh, to test what explains the differences.
face flux coefficient 'of': 1/|d| = 2/(h_P + h_N); 'pict': mean of the two cells' metrics, (1/h_P + 1/h_N)/2; wall 2/h. Centreline 'sym' (zero flux) or 'lag' (Dirichlet = last step's cell value).
time 'euler' or 'backward' (first step Euler, as OpenFOAM)."""
import numpy as np
def model(yf, dt, n, space, centre, time, every=2, K=5.0, nu=0.1):
    h = np.diff(yf); N = len(h); f = 2/(h[1:] + h[:-1]) if space == "of" else 0.5*(1/h[1:] + 1/h[:-1]); L = np.zeros((N, N))
    for j in range(N - 1): L[j, j] -= f[j]; L[j, j + 1] += f[j]; L[j + 1, j + 1] -= f[j]; L[j + 1, j] += f[j]
    L[0, 0] -= 2/h[0]; g = 2/h[-1] if centre == "lag" else 0.0; L[-1, -1] -= g
    L = nu*L/h[:, None]; g = nu*g/h[-1]; I = np.eye(N); M1 = np.linalg.inv(I/dt - L); M2 = np.linalg.inv(1.5*I/dt - L); u0 = u1 = np.zeros(N); out = [u1]
    for k in range(1, n + 1):
        b = np.full(N, K); b[-1] += g*u1[-1]
        u = M1 @ (b + u1/dt) if (time == "euler" or k == 1) else M2 @ (b + (2*u1 - 0.5*u0)/dt)
        u0, u1 = u1, u
        if k % every == 0: out.append(u1)
    return np.array(out)
