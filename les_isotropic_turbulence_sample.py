import os
# use GPU with lowest memory used, if available
from lib.util.GPU_info import get_available_GPU_id
cudaID = None
if __name__=="__main__":
    cudaID = str(get_available_GPU_id(active_mem_threshold=0.8, default=None))
    os.environ["CUDA_VISIBLE_DEVICES"] = cudaID

import numpy as np
import torch
assert torch.cuda.is_available()
cuda_device = torch.device("cuda")
cpu_device = torch.device("cpu")

import PISOtorch # core CUDA module
import PISOtorch_simulation # helper for PISO loop
from lib.turbulence.les import LESModel
from lib.turbulence.statistics import TimeSeries
from lib.util.logging import setup_run, get_logger, close_logging # logging and output

# Large-eddy simulation (LES) of decaying turbulence in a periodic box with an equidistant grid. There are no walls and no mean flow, so this tests the SGS model and the dissipation of the scheme.
# - decaying isotropic turbulence, the experiment of Comte-Bellot & Corrsin 1971 (https://doi.org/10.1017/S0022112071001599), as in the OpenFOAM tutorial pimpleFoam/LES/decayIsoTurb.
#   Starts with random velocities with the spectrum measured at t U0/M = 42, and is compared with the spectra measured at 98 and 171.
# - Taylor-Green vortex at Re=1600, with the DNS of Brachet et al. 1983 / the reference data of the High-Order CFD Workshop.

# Comte-Bellot & Corrsin 1971, table 3: wave number [1/cm], energy spectra E(k) [cm^3/s^2] at t U0/M = 42, 98, 171
CBC_SPECTRA = np.array([
    [0.20, 129, 106, 92.0], [0.25, 230, 196, 120], [0.30, 322, 195, 125], [0.40, 435, 202, 98.0], [0.50, 457, 168, 81.5], [0.70, 380, 127, 60.2], [1.00, 270, 79.2, 39.4],
    [1.50, 168, 47.8, 24.1], [2.00, 120, 34.6, 16.5], [2.50, 89.0, 28.6, 12.5], [3.00, 70.3, 23.1, 9.12], [4.00, 47.0, 14.3, 5.62], [6.00, 24.7, 5.95, 1.69], [8.00, 12.6, 2.23, 0.520],
    [10.0, 7.42, 0.900, 0.161], [12.5, 3.96, 0.363, 0.0520], [15.0, 2.33, 0.162, 0.0141], [17.5, 1.34, 0.0660, np.nan], [20.0, 0.800, 0.0330, np.nan]])
CBC_TIMES = np.array([0, 98-42, 171-42])*0.0508/10 # [s], grid of the wind tunnel M = 5.08 cm, U0 = 10 m/s


class PeriodicBox:
    """Fourier transforms, spectra and random velocities for a cube of size 2 pi with n^3 cells"""
    def __init__(self, n, device=cuda_device):
        self.n = n
        k = torch.fft.fftfreq(n, 1/n, device=device, dtype=torch.float64)
        self.k = torch.stack(torch.meshgrid(k, k, k)[::-1]) # xyz, as [3,z,y,x]
        self.k_mag = self.k.norm(dim=0)
        self.shell = torch.round(self.k_mag).long()
        self.nyquist = (self.k==-(n//2)).any(0)

    def spectrum(self, u):
        """u: [1,3,z,y,x]. Returns the wave numbers 0...n/2 and E(k), with sum(E) = kinetic energy"""
        uh = torch.fft.fftn(u[0].double(), dim=(1, 2, 3))/self.n**3
        E = torch.zeros(int(self.shell.max())+1, dtype=torch.float64, device=u.device).index_add_(0, self.shell.reshape(-1), 0.5*(uh.abs()**2).sum(0).reshape(-1))
        # the number of modes on a shell of the grid differs from the volume of the shell
        count = torch.bincount(self.shell.reshape(-1))
        k = torch.arange(len(E), device=u.device, dtype=torch.float64)
        E = E*(4*np.pi*(k**2 + 1/12)/count)
        return k[:self.n//2+1].cpu().numpy(), E[:self.n//2+1].cpu().numpy()

    def _project(self, uh):
        """divergence-free with respect to the central differences of the solver, which have the modified wave number sin(k h)/h"""
        km = torch.sin(self.k*2*np.pi/self.n)
        k2 = (km**2).sum(0).clamp(min=1e-20)
        uh = uh - km*((km*uh).sum(0)/k2)
        uh[:, self.nyquist] = 0
        uh[:, 0, 0, 0] = 0
        return uh

    def rescale(self, u, E_fn):
        """scales the Fourier modes of u, such that the energy spectrum is E_fn(k) for all k<=n/2, zero for larger k"""
        uh = self._project(torch.fft.fftn(u[0].double(), dim=(1, 2, 3)))
        k, E = self.spectrum(torch.fft.ifftn(uh, dim=(1, 2, 3)).real[None])
        target = E_fn(k)
        s = np.sqrt(target/np.maximum(E, 1e-30)); s[0] = 0
        s = torch.nn.functional.pad(torch.from_numpy(s).to(u.device), (0, int(self.shell.max())+1-len(s)))
        return torch.fft.ifftn(uh*s[self.shell], dim=(1, 2, 3)).real[None]

    def random_velocity(self, E_fn, seed=0):
        rng = torch.Generator().manual_seed(seed)
        return self.rescale(torch.randn(1, 3, self.n, self.n, self.n, generator=rng, dtype=torch.float64).to(self.k.device), E_fn)


def make_periodic_box(n, viscosity, velocity, dtype=torch.float32):
    domain = PISOtorch.Domain(3, torch.tensor([viscosity], dtype=dtype, device=cpu_device), passiveScalarChannels=0, name="PeriodicBox", device=cuda_device, dtype=dtype)
    x = torch.linspace(0, 2*np.pi, n+1, dtype=torch.float64)
    grid = torch.stack(torch.meshgrid(x, x, x)[::-1])[None].to(dtype) # xyz, as [1,3,z,y,x]
    block = domain.CreateBlock(vertexCoordinates=grid.to(cuda_device).contiguous(), name="Box") # blocks are periodic by default
    domain.PrepareSolve()
    block.setVelocity(velocity.to(cuda_device).to(dtype).contiguous())
    domain.UpdateDomainData()
    return domain


def simulate_box(log_dir, n, viscosity, velocity, output_times, model="DYNAMIC_SMAGORINSKY", model_args={}, time_scheme="BDF2", pressure_predictor=True, incremental_pressure=False, CFL=0.2, pressure_tol=1e-7, dp=False,
        output_fn=None, STOP_FN=lambda: False):
    """
    output_times: ascending times > 0 at which output_fn(time, velocity) is called
    returns the time series with the columns time, time step, kinetic energy, viscous dissipation and SGS dissipation of the resolved velocity
    """
    domain = make_periodic_box(n, viscosity, velocity, dtype=torch.float64 if dp else torch.float32)
    les = LESModel(domain, model=model, **model_args)

    def energy(domain):
        # called after the step. The gradient and SGS viscosity are the ones of the new velocity
        domain.UpdateDomainData()
        G = les.velocity_gradient()
        S2 = 0.5*((G + G.transpose(1, 2))**2).sum((1, 2)) # 2 S_ij S_ij
        nut = les.compute_viscosity(G)
        return [float(_) for _ in (0.5*(domain.getBlock(0).velocity.double()**2).sum(1).mean(), viscosity*S2.double().mean(), (nut*S2).double().mean())]
    series = TimeSeries(energy)

    sim = PISOtorch_simulation.Simulation(domain=domain, prep_fn={"PRE": les.update, "POST": series.record}, time_scheme=time_scheme, pressure_predictor=pressure_predictor, incremental_pressure=incremental_pressure,
            substeps="ADAPTIVE", adaptive_CFL=CFL, time_step=1., corrector_steps=2, advection_tol=1e-7, pressure_tol=pressure_tol, pressure_return_best_result=True,
            non_orthogonal=False, log_interval=0, log_images=False, norm_vel=True, log_dir=log_dir, stop_fn=STOP_FN)
    t = 0
    for t_out in output_times:
        sim.time_step = float(t_out-t)
        if not sim.run(1, log_domain=False): break
        t = t_out
        if output_fn is not None: output_fn(t, domain.getBlock(0).velocity)
    return series.array


def isotropic_turbulence_sample(log_dir, name, n=64, box=0.09*2*np.pi, viscosity=1.5e-5, develop_time=0.05, model="DYNAMIC_SMAGORINSKY", STOP_FN=lambda: False, **kwargs):
    # box: size [m], 0.09*2*pi in the OpenFOAM tutorial
    # viscosity: [m^2/s]
    # develop_time: [s]. The random velocity has no turbulent structures (no energy transfer to small scales). It is simulated for this time and then rescaled to the initial spectrum. 0 to deactivate
    LOG = get_logger("LESBox")
    if STOP_FN(): return
    os.makedirs(log_dir, exist_ok=True)
    length = box/(2*np.pi)
    k_ref, E_ref = CBC_SPECTRA[:,0]*100, CBC_SPECTRA[:,1:]*1e-6
    u_rms = 0.222 # [m/s], at t U0/M = 42
    vel = u_rms*np.sqrt(1.5)
    E_scale = vel**2*length # simulation: length and velocity are 1
    def E_init(k):
        k_si = np.maximum(k, 1e-10)/length
        E = np.exp(np.interp(np.log(k_si), np.log(k_ref), np.log(E_ref[:,0])))
        return E*np.where(k_si<k_ref[0], (k_si/k_ref[0])**2, 1)/E_scale

    spectral = PeriodicBox(n)
    u = spectral.random_velocity(E_init)
    args = dict(kwargs, n=n, viscosity=viscosity/(vel*length), model=model, STOP_FN=STOP_FN)
    if develop_time>0:
        out = []
        simulate_box(None, velocity=u, output_times=[develop_time*vel/length], output_fn=lambda t, u: out.append(u.clone()), **args)
        u = spectral.rescale(out[-1], E_init)

    spectra = {0.: spectral.spectrum(u)}
    def output(t, u):
        t = t*length/vel
        spectra[t] = spectral.spectrum(u)
        i = int(np.argmin(np.abs(CBC_TIMES-t)))
        if abs(CBC_TIMES[i]-t)<1e-6:
            # compare the energy of the resolved wave numbers
            k, E = spectra[t]
            r = (k>=2) & (k<=n//2)
            ref = np.exp(np.interp(np.log(k[r]/length), np.log(k_ref), np.log(E_ref[:,i])))/E_scale
            LOG.info("%s t U0/M = %d: energy of k=2...%d: %.04f, experiment %.04f", name, 42+t*10/0.0508, n//2, E[r].sum(), ref.sum())
    series = simulate_box(log_dir, velocity=u, output_times=CBC_TIMES[1:]*vel/length, output_fn=output, **args)
    res = {"k": spectra[0.][0]/length, "times": np.array(list(spectra)), "E": np.array([E*E_scale for _, E in spectra.values()]),
        "series": series*np.array([length/vel, length/vel, vel**2, vel**3/length, vel**3/length])}
    np.savez(os.path.join(log_dir, name+".npz"), **res)
    return res


def plot_spectra(results, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 6))
    for i in range(3): ax.loglog(CBC_SPECTRA[:,0]*100, CBC_SPECTRA[:,1+i]*1e-6, "ko", ms=5, mfc="none", label=None if i else "Comte-Bellot & Corrsin 1971")
    for j, (name, r) in enumerate(results.items()):
        for i, E in enumerate(r["E"]): ax.loglog(r["k"][1:], E[1:], "C%d"%j, label=None if i else name)
    ax.set_xlim(8, 1000); ax.set_ylim(1e-6, 1e-3); ax.set_xlabel("wave number k [1/m]"); ax.set_ylabel("E(k) [m^3/s^2]"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def taylor_green_velocity(n):
    x = (torch.arange(n, dtype=torch.float64)+0.5)*2*np.pi/n
    z, y, x = torch.meshgrid(x, x, x)
    return torch.stack([torch.sin(x)*torch.cos(y)*torch.cos(z), -torch.cos(x)*torch.sin(y)*torch.cos(z), torch.zeros_like(x)])[None]

def taylor_green_sample(log_dir, name, n=64, Re=1600, end_time=20., model="SIGMA", outputs=20, output_fn=None, **kwargs):
    os.makedirs(log_dir, exist_ok=True)
    series = simulate_box(log_dir, n, 1/Re, taylor_green_velocity(n), np.linspace(0, end_time, outputs+1)[1:], model=model, output_fn=output_fn, **kwargs)
    np.savez(os.path.join(log_dir, name+".npz"), series=series)
    return series


if __name__=="__main__":
    # create a new directory <time-step>_<name> in ./test_runs to use as base output directory
    run_dir = setup_run("./test_runs", name="les-isotropic-turbulence-sample")
    LOG = get_logger("Main")
    stop_handler = PISOtorch_simulation.StopHandler(LOG)
    stop_handler.register_signal()

    results = {}
    for model in ["DYNAMIC_SMAGORINSKY", "SMAGORINSKY", "WALE", "SIGMA", "NONE"]:
        # homogeneous turbulence: the coefficient of the dynamic model is averaged over the box
        args = {"average_axes": (0,1,2)} if model=="DYNAMIC_SMAGORINSKY" else {}
        results[model] = isotropic_turbulence_sample(run_dir, "CBC_"+model, n=64, model=model, model_args=args, STOP_FN=stop_handler)
        if stop_handler(): break
    else:
        plot_spectra(results, os.path.join(run_dir, "spectra.png"))

    stop_handler.unregister_signal()
    close_logging()
