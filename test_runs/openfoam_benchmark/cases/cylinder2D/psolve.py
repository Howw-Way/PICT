"""Linear solver for PICT's pressure system through its own option scipy_solve_pressure (Simulation.linear_solve_scipy, a sparse direct solve per call): the same system, solved to a TRUE residual.
Reason: on non-orthogonal grids PICT keeps the direct neighbours of the corner terms in the matrix, so P is not symmetric; CG's recursive residual then departs from the true one and stalls (probe_solver.py).
Here: GCR on A x = b, right-preconditioned with a sparse LU of an earlier P (A changes little per step), started from the last solution, stopped at rms(b - A x) < tol."""
import numpy as np, torch, scipy.sparse as sp, scipy.sparse.linalg as sl

class PressureLU:
    def __init__(self, tol=1e-12, max_it=12): self.tol, self.max_it, self.lu, self.x, self.idx = tol, max_it, None, None, None; self.its = self.calls = self.facts = 0; self.worst = 0.0
    def __call__(self, csrMat, rhs, x=None):
        v = csrMat.value.cpu().numpy()
        if self.idx is None: self.idx = csrMat.index.cpu().numpy().copy(), csrMat.row.cpu().numpy().copy() # the pattern is fixed
        n = csrMat.getRows(); A = sp.csr_matrix((v, *self.idx), shape=(n, n)); b = rhs.detach().cpu().numpy().ravel(); self.calls += 1
        fresh = self.lu is None
        if fresh: self.factor(A)
        while True:
            y, res, it = self.gcr(A, b); self.its += it
            if res < self.tol: break
            if fresh: raise RuntimeError("pressure solve: residual %.2e after %d iterations with a new factorization" % (res, it))
            self.factor(A); fresh = True
        self.worst = max(self.worst, res); self.x = y; return torch.as_tensor(y, dtype=rhs.dtype, device=rhs.device).reshape(rhs.shape).contiguous()
    def factor(self, A): self.lu = sl.splu(A.tocsc()); self.facts += 1
    def gcr(self, A, b):
        n = len(b); x = np.zeros(n) if self.x is None else self.x.copy(); r = b - A @ x; Z, Q = [], []; res = np.sqrt(r @ r/n)
        for it in range(self.max_it):
            if res < self.tol: break
            z = self.lu.solve(r); q = A @ z
            for zz, qq in zip(Z, Q): c = qq @ q; z -= c*zz; q -= c*qq
            c = 1/np.sqrt(q @ q); z *= c; q *= c; Z.append(z); Q.append(q); a = q @ r; x += a*z; r -= a*q; res = np.sqrt(r @ r/n)
        r = b - A @ x; return x, np.sqrt(r @ r/n), len(Q)
    def stats(self): return "LU solver: %d solves, %.1f iterations each, %d factorizations, worst true residual %.1e" % (self.calls, self.its/max(self.calls, 1), self.facts, self.worst)
