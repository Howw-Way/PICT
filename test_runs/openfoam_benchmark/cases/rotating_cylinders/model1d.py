"""Steady 1D replica of the azimuthal momentum balance on the radial mesh, nu [ (1/r) d(r du/dr)/dr - u/r^2 ] = 0, finite volumes with face flux coefficient
'of' = 1/|d| = 2/(h_P + h_N) or 'pict' = mean of the two cells' metrics (1/h_P + 1/h_N)/2 (wall: 2/h for both). Returns u, torque_inner, torque_outer (from the wall fluxes)."""
import numpy as np, exact as E
def steady(rf, space):
    h = np.diff(rf); r = 0.5*(rf[1:] + rf[:-1]); N = len(h); f = 2/(h[1:] + h[:-1]) if space == "of" else 0.5*(1/h[1:] + 1/h[:-1]); A = np.zeros((N, N)); b = np.zeros(N)
    for j in range(N - 1): g = f[j]*rf[j + 1]; A[j, j] -= g; A[j, j + 1] += g; A[j + 1, j + 1] -= g; A[j + 1, j] += g
    A[0, 0] -= 2/h[0]*rf[0]; b[0] -= 2/h[0]*rf[0]*E.OM*E.R1; A[-1, -1] -= 2/h[-1]*rf[-1]; A[np.arange(N), np.arange(N)] -= np.log(rf[1:]/rf[:-1]) # int u/r dr
    u = np.linalg.solve(A, b); ti = 2*np.pi*E.NU*rf[0]**2*(E.OM*E.R1 - u[0])/(h[0]/2) + 2*np.pi*E.NU*E.OM*E.R1**2; to = 2*np.pi*E.NU*rf[-1]**2*u[-1]/(h[-1]/2); return r, u, ti, to
