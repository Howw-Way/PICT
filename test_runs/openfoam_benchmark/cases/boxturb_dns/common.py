"""Shared by all scripts of this case: field layout [comp,z,y,x] (cell order of blockMesh, x fastest), spectral tools, energy budget terms."""
import os, sys, re, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "../../lib")); import ofbench as B
NU, DT, L = 0.025, 0.025, 1.0
P2 = 2*np.pi

def read_field(path):
    """internalField of an ASCII field -> [z,y,x] or [comp,z,y,x] (cubic single-block blockMesh)."""
    t = B._body(B._read(path)); t = t[t.index("internalField"):]
    m = re.match(r"\w+\s+nonuniform\s*List<\w+>\s*(\d+)", t)
    if not m: n = 1; v = B.Case._values(t, 1); return v # uniform
    n = int(m.group(1)); N = int(round(n**(1/3.))); v = B.Case._values(t, n)
    return v.reshape(N, N, N) if v.ndim == 1 else np.moveaxis(v.reshape(N, N, N, -1), -1, 0)

def write_field(path, name, v, dims):
    vec = v.ndim == 4; n = v[0].size if vec else v.size
    with open(path, "w") as f:
        f.write("FoamFile { version 2.0; format ascii; class vol%sField; object %s; }\ndimensions %s;\ninternalField nonuniform List<%s>\n%d\n(\n" % ("Vector" if vec else "Scalar", name, dims, "vector" if vec else "scalar", n))
        if vec: np.savetxt(f, np.moveaxis(v, 0, -1).reshape(-1, 3), fmt="(%.15g %.15g %.15g)")
        else: np.savetxt(f, v.ravel(), fmt="%.15g")
        f.write(")\n;\nboundaryField { \".*\" { type cyclic; } }\n")

def centres(N): x = (np.arange(N) + 0.5)/N; z, y, x = np.meshgrid(x, x, x, indexing="ij"); return x, y, z

def wavenumbers(N):
    k = P2*np.fft.fftfreq(N, 1/N); kz, ky, kx = np.meshgrid(k, k, k, indexing="ij"); return np.stack([kx, ky, kz])

def resample(v, M):
    """Trigonometric interpolation of cell-centre values [...,N,N,N] to the cell centres of an M^3 grid (exact for band-limited fields; the Nyquist mode is dropped)."""
    N = v.shape[-1]; h = np.fft.fftn(v, axes=(-3, -2, -1)); n = np.fft.fftfreq(N, 1/N).round().astype(int); m = np.fft.fftfreq(M, 1/M).round().astype(int)
    keep = [i for i in n if abs(i) < min(N, M)/2]; a = [list(n).index(i) for i in keep]; b = [list(m).index(i) for i in keep]
    s = np.exp(1j*np.pi*np.array(keep)*(1/M - 1/N)); o = np.zeros(v.shape[:-3] + (M, M, M), complex)
    o[(Ellipsis,) + np.ix_(b, b, b)] = h[(Ellipsis,) + np.ix_(a, a, a)]*s[:, None, None]*s[None, :, None]*s[None, None, :]
    return np.fft.ifftn(o, axes=(-3, -2, -1)).real*(M/N)**3

def project(v):
    """Spectral projection to a solenoidal field; returns (solenoidal part, energy fraction removed)."""
    k = wavenumbers(v.shape[-1]).copy(); N = v.shape[-1]; k[np.abs(k) > P2*(N/2 - 0.5)] = 0; k2 = (k**2).sum(0); k2[k2 == 0] = 1
    h = np.fft.fftn(v, axes=(1, 2, 3)); d = (k*h).sum(0)/k2; g = h - k*d; s = np.fft.ifftn(g, axes=(1, 2, 3)).real
    return s, float(((v - s)**2).sum()/(v**2).sum())

def lap(v):
    """Compact 2nd-order Laplacian (the diffusion operator of both solvers on this mesh)."""
    return sum(np.roll(v, 1, a) + np.roll(v, -1, a) for a in (-1, -2, -3))*v.shape[-1]**2 - 6*v*v.shape[-1]**2

def grad(v, spectral=False):
    """[comp,z,y,x] -> G[i,j] = du_i/dx_j, central differences (Gauss linear) or spectral."""
    N = v.shape[-1]
    if not spectral: return np.stack([(np.roll(v, -1, a) - np.roll(v, 1, a))*N/2 for a in (-1, -2, -3)], 1)
    k = wavenumbers(N).copy(); k[np.abs(k) > P2*(N/2 - 0.5)] = 0; h = np.fft.fftn(v, axes=(1, 2, 3)); return np.fft.ifftn(1j*h[:, None]*k[None], axes=(2, 3, 4)).real

def vorticity(v, spectral=False):
    G = grad(v, spectral); return np.stack([G[2, 1] - G[1, 2], G[0, 2] - G[2, 0], G[1, 0] - G[0, 1]])

def tke(v): return 0.5*float((v**2).sum(0).mean())
def eps_h(v, nu=NU): return -nu*float((v*lap(v)).sum(0).mean()) # dissipation of the discrete diffusion operator
def eps_s(v, nu=NU): return nu*float((grad(v, True)**2).sum((0, 1)).mean())
def enstrophy(v, spectral=False): return 0.5*float((vorticity(v, spectral)**2).sum(0).mean()) # 0.5<|w|^2>, as the OpenFOAM enstrophy function object averaged over the box

def spectrum(v):
    """Energy per integer shell n-1/2 <= |k| L/2pi < n+1/2; sums to tke(v) - mean flow energy."""
    N = v.shape[-1]; h = np.fft.fftn(v, axes=(1, 2, 3))/N**3; e = 0.5*(np.abs(h)**2).sum(0); k = np.sqrt((wavenumbers(N)**2).sum(0))/P2
    s = np.rint(k).astype(int); return np.arange(s.max() + 1), np.bincount(s.ravel(), e.ravel())

def rel(a, b, scale=None): # rms of the difference relative to the rms of b
    return float(np.sqrt(((np.asarray(a) - b)**2).mean())/(scale or np.sqrt((np.asarray(b)**2).mean())))
