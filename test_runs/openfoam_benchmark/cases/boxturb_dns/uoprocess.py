"""dnsFoam's forcing in Python, bit-compatible with OpenFOAM v2412 (UOprocess.C, Random.C, Rand48.H, fft.C, Kmesh.C of https://dl.openfoam.com/source/v2412/OpenFOAM-v2412.tgz).
Per mode in Klower < |K| < Kupper: f <- (1 - alpha dt) f + Scale sigma sqrt(dt) xi, Scale = (Kupper - Klower) Ncells^(1/3), force = Re+Im of the inverse FFT of (K/|K| x f)/sqrt(Ncells)."""
from common import *
class Rand48:
    def __init__(s, seed): s.x = (seed << 16) | 0x330e; s.g = None
    def raw(s): s.x = (s.x*0x5DEECE66D + 0xB) & ((1 << 48) - 1); return s.x >> 17
    def u01(s): a = s.raw(); return (a + s.raw()*2.0**31)/2.0**62 # std::uniform_real_distribution<double> on a 31 bit generator
    def gauss(s):
        if s.g is not None: g, s.g = s.g, None; return g
        while True:
            a = 2*s.u01() - 1; b = 2*s.u01() - 1; r = a*a + b*b
            if 0 < r < 1: break
        f = np.sqrt(-2*np.log(r)/r); s.g = a*f; return b*f
class UOForce:
    def __init__(s, N=16, dt=DT, alpha=0.81532, sigma=0.090295, kl=7., ku=10., seed=123456):
        l = 1 - 1/N; k = (np.arange(N) - N//2)*P2/l; K = np.stack(np.meshgrid(k, k, k, indexing="ij")) # component 0 varies along the SLOWEST index, as in Kmesh.C (blockMesh cells: z)
        m = np.sqrt((K**2).sum(0)); s.band = np.argwhere((m**2 < ku**2) & (m**2 > kl**2 + 1e-15)); s.K = K/(m + 1e-6); s.N = N; s.rng = Rand48(seed); s.dt = dt; s.alpha = alpha
        s.amp = (ku - kl)*N*sigma*np.sqrt(dt); s.f = {tuple(b): s.amp*s.noise() for b in s.band}
    def noise(s): # g++ evaluates the constructor arguments from right to left: z.imag, z.real, y.imag, ...
        g = [s.rng.gauss() for _ in range(6)][::-1]; return np.array([g[0] + 1j*g[1], g[2] + 1j*g[3], g[4] + 1j*g[5]])
    def step(s):
        F = np.zeros((3,) + (s.N,)*3, complex)
        for b in map(tuple, s.band): s.f[b] = (1 - s.alpha*s.dt)*s.f[b] + s.amp*s.noise(); F[(slice(None),) + b] = np.cross(s.K[(slice(None),) + b], s.f[b])
        r = np.fft.ifftn(np.fft.ifftshift(F, axes=(1, 2, 3)), axes=(1, 2, 3))*s.N**3/np.sqrt(s.N**3); return r.real + r.imag
if __name__ == "__main__":
    d = np.load("of/ext_force.npz"); g = UOForce(); print("forced modes", len(g.band)); e = [np.abs(g.step() - f).max() for f in d["force"]]
    print("max |force|", np.abs(d["force"]).max(), "largest difference Python - OpenFOAM over 400 steps", max(e))
    t = np.load("of/tutorial.npz"); print("dnsFoamF identical to dnsFoam:", np.array_equal(t["U"], d["U"]))
    F = d["force"]; print("mean force", np.abs(F.mean((2, 3, 4))).max(), "compressive fraction of the force", project(F[200])[1])
    u = np.load("of/ext_unforced_cubic.npz"); print("unforced: max |force|", np.abs(u["force"]).max(), "max |mean U|", np.abs(u["U"].mean((2, 3, 4))).max())
