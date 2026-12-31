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
import lib.data.shapes as shapes # mesh generation
from lib.turbulence.les import LESModel, MeanVelocityForce
from lib.turbulence.statistics import FlowStatistics, TimeSeries
from lib.turbulence.checkpoint import Checkpoint
from lib.util.logging import setup_run, get_logger, close_logging # logging and output

# Large-eddy simulation (LES) of the turbulent channel flow at Re_tau ~ 395, as in the OpenFOAM tutorial incompressible/pimpleFoam/LES/periodicPlaneChannel (previously 'channel395').
# Two walls in y, periodic in stream-wise (x) and span-wise (z) direction. The flow rate is constant and the wall shear stress, i.e. Re_tau, is a result of the simulation.
# Units: channel half-height delta = 1 and bulk velocity Ubar = 1.
# Reference: DNS of Moser, Kim & Mansour 1999 (https://doi.org/10.1063/1.869966). To plot it, place chan395.means and chan395.reystress
#   from https://turbulence.oden.utexas.edu/data/MKM/chan395/profiles in ./data/les.

def make_channel_grid(res_x:int, res_y:int, res_z:int, length:float, depth:float, grading:float, dtype=torch.float32):
    # like the blockMesh of OpenFOAM: geometric grading from the walls to the center, the cells at the center are larger by the factor 'grading'
    assert res_y%2==0
    n = res_y//2
    r = grading**(1/(n-1))
    w = np.concatenate([[0], np.cumsum(r**np.arange(n))])
    w = w/w[-1]
    y = np.concatenate([0.5*w, 1-0.5*w[::-1][1:]])
    grid = shapes.generate_grid_vertices_2D([res_y+1, res_x+1], [(0, 0), (length, 0), (0, 2), (length, 2)], None, x_weights=list(y), dtype=dtype)
    return shapes.extrude_grid_z(grid, res_z, start_z=0, end_z=depth)

def make_initial_velocity(block, Re_bulk:float, noise:float=0.3, seed:int=0):
    # Reichardt's law of the wall for the mean velocity, with random divergence-free (stream-wise vortices and streaks) perturbations of a few wave lengths
    x, y, z = block.getCellCoordinates()[0].double()
    lx, lz = x.max()+x.min(), z.max()+z.min()
    Re_tau = 0.09*(2*Re_bulk)**0.88 # Pope 2000
    y_plus = (1-torch.abs(1-y))*Re_tau
    u = torch.log1p(0.41*y_plus)/0.41 + 7.8*(1 - torch.exp(-y_plus/11) - y_plus/11*torch.exp(-y_plus/3))
    u = u*Re_tau/Re_bulk
    rng = np.random.default_rng(seed)
    f = torch.sin(np.pi*y/2)**2 # zero at the walls, with zero gradient
    v, w, du = torch.zeros_like(u), torch.zeros_like(u), torch.zeros_like(u)
    for kz in range(1, 7):
        for kx in range(0, 4):
            a, p, q = rng.normal(), *rng.uniform(0, 2*np.pi, 2)
            c = noise*a/(kz+kx)
            phase_x = torch.cos(2*np.pi*kx*x/lx + q)
            # stream function in the y-z plane
            v += c*f*torch.cos(2*np.pi*kz*z/lz + p)*phase_x
            w -= c*(np.pi/2*torch.sin(np.pi*y))/(2*np.pi*kz/lz)*torch.sin(2*np.pi*kz*z/lz + p)*phase_x
            du -= c*f*torch.cos(2*np.pi*kz*z/lz + p)*torch.cos(2*np.pi*kx*x/lx + 2*q)
    return torch.stack([u*(1+0.2*du), 0.2*v, 0.2*w])[None].to(block.velocity.dtype).contiguous()

def makeChannelLESSetup(res_x:int, res_y:int, res_z:int, length:float, depth:float, grading:float, Re_bulk:float, initial_velocity=None, dtype=torch.float32):
    # Re_bulk: Ubar*delta/nu
    # initial_velocity: tensor with shape 1,3,z,y,x or None
    viscosity = torch.tensor([1/Re_bulk], dtype=dtype, device=cpu_device)
    domain = PISOtorch.Domain(3, viscosity, passiveScalarChannels=0, name="DomainChannel", device=cuda_device, dtype=dtype)
    grid = make_channel_grid(res_x, res_y, res_z, length, depth, grading, dtype=dtype)
    block = domain.CreateBlock(vertexCoordinates=grid.to(cuda_device).contiguous(), name="BlockChannel")
    block.CloseBoundary("-y") # also closes +y, as they are connected via the default periodic boundary
    domain.PrepareSolve()
    if initial_velocity is None: initial_velocity = make_initial_velocity(block, Re_bulk)
    block.setVelocity(initial_velocity.to(cuda_device).to(dtype).contiguous())
    domain.UpdateDomainData()
    return domain

def load_reference(Re_tau_ref:int, path="./data/les"):
    try:
        m, r = [np.loadtxt(os.path.join(path, "chan%d.%s"%(Re_tau_ref, n)), comments="#") for n in ("means", "reystress")]
    except OSError:
        return None
    return {"y": m[:,0], "y+": m[:,1], "U+": m[:,2], "uu+": r[:,2], "vv+": r[:,3], "ww+": r[:,4], "uv+": r[:,5]}

def get_channel_profiles(stats, les, tau_wall):
    # profiles over the half channel in wall units, averaged over both halves
    nu = float(les.domain.viscosity)
    y = les.domain.getBlock(0).getCellCoordinates()[0,1,0,:,0].double().cpu().numpy()
    R = stats.results()[0]
    n = len(y)//2
    sym = lambda q, s=1: 0.5*(q[:n] + s*q[::-1][:n])
    u_tau = np.sqrt(tau_wall)
    dUdy = np.gradient(R["U"][0], y)
    return {"y": y[:n], "y+": y[:n]*u_tau/nu, "U+": sym(R["U"][0])/u_tau, "uu+": sym(R["R"][0])/tau_wall, "vv+": sym(R["R"][1])/tau_wall, "ww+": sym(R["R"][2])/tau_wall,
            "uv+": sym(R["R"][3], -1)/tau_wall, "nut/nu": sym(R["nut"])/nu, "uv_sgs+": -sym(R["nut"]*dUdy, -1)/tau_wall, "u_tau": u_tau, "Re_tau": u_tau/nu}

def plot_channel_profiles(profiles, reference, path):
    # profiles: dict of name -> output of get_channel_profiles()
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    if reference is not None:
        ax[0].semilogx(reference["y+"][1:], reference["U+"][1:], "k", label="DNS")
        for q, s in {"uu+": "-", "vv+": "--", "ww+": "-."}.items(): ax[1].plot(reference["y+"], np.sqrt(reference[q]), "k"+s)
        ax[2].plot(reference["y"], -reference["uv+"], "k")
    for i, (name, p) in enumerate(profiles.items()):
        c = "C%d"%i
        ax[0].semilogx(p["y+"], p["U+"], c, marker=".", label="%s, Re_tau %.0f"%(name, p["Re_tau"]))
        for q, s in {"uu+": "-", "vv+": "--", "ww+": "-."}.items(): ax[1].plot(p["y+"], np.sqrt(np.maximum(p[q], 0)), c+s)
        ax[2].plot(p["y"], -p["uv+"], c)
    ax[0].legend(fontsize=8)
    for a, x, y in zip(ax, ("y+", "y+", "y/delta"), ("U+", "u, v, w rms+ (resolved)", "-<u'v'>+ (resolved)")): a.set_xlabel(x); a.set_ylabel(y); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)

RUN_ID = 0

def les_channel_flow_sample(log_dir, name, iterations=40, time_step=5.0, res_x=40, res_y=50, res_z=30, length=4., depth=2., grading=10.7, Re_bulk=6675, start_statistics=60.,
        model="WALE", model_args={}, time_scheme="BDF2", pressure_predictor=True, adaptive_CFL=0.4, pressure_tol=1e-7, initial_velocity=None, Re_tau_ref=395,
        checkpoint_path=None, max_wall_time=None, log_images=False, dp=False, STOP_FN=lambda: False):
    # iterations, time_step: number of outputs and the time between them in units of delta/Ubar. The time steps of the simulation are set from the CFL number.
    # Re_bulk: Ubar*delta/nu, 6675 in the OpenFOAM tutorial. The DNS with Re_tau 392 has 6882.
    # start_statistics: time when the averaging of the statistics starts, has to be long enough for the turbulence to develop
    # model, model_args: SGS model and additional arguments for LESModel
    # checkpoint_path, max_wall_time: file to save the state to after every iteration. If it exists the simulation continues from there. Stops after max_wall_time seconds.
    global RUN_ID
    if STOP_FN(): return
    LOG = get_logger("LESChannel")
    dtype = torch.float64 if dp else torch.float32
    log_dir = os.path.join(log_dir, "%04d_les_channel_%s"%(RUN_ID, name))
    LOG.info("LES channel flow #%d '%s' with resolution %dx%dx%d, size %.02fx2x%.02f, Re_bulk %.0f, SGS model %s %s, %s with CFL %.02f",
             RUN_ID, name, res_x, res_y, res_z, length, depth, Re_bulk, model, model_args, time_scheme, adaptive_CFL)

    domain = makeChannelLESSetup(res_x, res_y, res_z, length, depth, grading, Re_bulk, initial_velocity=initial_velocity, dtype=dtype)
    force = MeanVelocityForce(domain, [1., 0, 0], initial_force=0.0035)
    les = LESModel(domain, model=model, force=force, **model_args)
    stats = FlowStatistics(domain, les, mean_axes=(0, 2), start_time=start_statistics)
    nu = 1/Re_bulk
    # wall shear stress, bulk velocity, force. The latter are the values before the step
    series = TimeSeries(lambda domain: (float(sum(t.mean() for t in les.wall_shear_stress())/2), force.last[0], force.force))

    sim = PISOtorch_simulation.Simulation(domain=domain, prep_fn={"PRE": les.update, "POST": [stats.record, series.record]},
            time_scheme=time_scheme, pressure_predictor=pressure_predictor,
            substeps="ADAPTIVE", adaptive_CFL=adaptive_CFL, time_step=time_step, corrector_steps=2,
            advection_tol=1e-6, pressure_tol=pressure_tol, pressure_return_best_result=True,
            advect_non_ortho_steps=1, pressure_non_ortho_steps=1, non_orthogonal=False, # the grid is orthogonal
            log_interval=1, log_images=log_images, norm_vel=True, log_dir=log_dir, stop_fn=STOP_FN)

    checkpoint = Checkpoint(checkpoint_path, sim, max_wall_time, stats=stats, series=series, force=force) if checkpoint_path else None
    if checkpoint and checkpoint.load():
        LOG.info("Continue from t=%.01f", sim.total_time)
    elif time_scheme=="EULER" or initial_velocity is None:
        sim.make_divergence_free()
    sim.stop_fn = lambda: STOP_FN() or (checkpoint is not None and checkpoint.should_stop)

    result = {}
    def log_fn(domain, it, **kwargs):
        recent = series.mean(sim.total_time-time_step)
        LOG.info("t=%.01f: Re_tau %.01f, bulk velocity %.04f, mean/max nu_t/nu %.02f/%.02f, mean time step %.02e",
                 sim.total_time, np.sqrt(recent[0])/nu, recent[1], les.nut.mean()/nu, les.nut.max()/nu, series.array[-20:,1].mean())
        if stats.time>0:
            result.update(get_channel_profiles(stats, les, series.mean(start_statistics)[0]))
            result["history"] = series.array
            np.savez(os.path.join(log_dir, "profiles.npz"), **result)
        if checkpoint: checkpoint.save()
    sim.log_fn = log_fn

    sim.run(iterations - int(round(sim.total_time/time_step)), log_domain=False)

    if result:
        plot_channel_profiles({name: result}, load_reference(Re_tau_ref), os.path.join(log_dir, "profiles.png"))
        LOG.info("mean Re_tau %.01f, from the force %.01f", result["Re_tau"], np.sqrt(series.mean(start_statistics)[2])/nu)
    RUN_ID += 1
    return result


if __name__=="__main__":
    # create a new directory <time-step>_<name> in ./test_runs to use as base output directory
    run_dir = setup_run("./test_runs", name="les-channel-flow-sample")
    LOG = get_logger("Main")
    stop_handler = PISOtorch_simulation.StopHandler(LOG)
    stop_handler.register_signal()

    # the OpenFOAM tutorial: 40x50x30 cells, WALE
    les_channel_flow_sample(run_dir, name="Re395_WALE", model="WALE", iterations=40, time_step=5.0, start_statistics=60., STOP_FN=stop_handler)

    # other SGS models
    #les_channel_flow_sample(run_dir, name="Re395_sigma", model="SIGMA", STOP_FN=stop_handler)
    #les_channel_flow_sample(run_dir, name="Re395_dynSmag", model="DYNAMIC_SMAGORINSKY", model_args={"filter_axes": (0,2), "average_axes": (0,2)}, STOP_FN=stop_handler)
    #les_channel_flow_sample(run_dir, name="Re395_Smag", model="SMAGORINSKY", model_args={"coefficient": 0.1, "wall_damping": "vanDriest"}, STOP_FN=stop_handler)
    #les_channel_flow_sample(run_dir, name="Re395_noSGS", model="NONE", STOP_FN=stop_handler)

    stop_handler.unregister_signal()
    close_logging()
