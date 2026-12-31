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

# Large-eddy simulation (LES) of the separated flow over periodic hills, ERCOFTAC case UFR 3-30 and OpenFOAM tutorial pimpleFoam/LES/periodicHill.
# The flow separates from the curved surface behind the hill crest and reattaches on the flat floor. Both positions are a result of the simulation and sensitive to the turbulence.
# Domain: 9h x 3.035h x 4.5h, periodic in stream-wise (x) and span-wise (z) direction, no-slip walls at the bottom and top. A force keeps the flow rate constant.
# Units: hill height h = 1 and bulk velocity above the crest Ub = 1. Re = Ub*h/nu
# References: Froehlich et al. 2005 (https://doi.org/10.1017/S0022112004002812), Breuer et al. 2009 (https://doi.org/10.1016/j.compfluid.2008.05.002)
#   data: https://kbwiki.ercoftac.org/w/index.php/UFR_3-30_Test_Case, place the files UFR3-30_* in ./data/les/hill

LENGTH, HEIGHT, DEPTH, CREST_GAP = 9., 3.035, 4.5, 2.035

def hill_height(x):
    # Almeida et al. 1993, cubic splines in mm with h=28
    x = np.asarray(x, dtype=np.float64)
    x = np.minimum(x, LENGTH-x)*28
    c = [(9,  28.,               0.,                  6.775070969851E-03,  -2.124527775800E-03),
         (14, 2.507355893131E+01, 9.754803562315E-01, -1.016116352781E-01,  1.889794677828E-03),
         (20, 2.579601052357E+01, 8.206693007457E-01, -9.055370274339E-02,  1.626510569859E-03),
         (30, 4.046435022819E+01, -1.379581654948E+00, 1.945884504128E-02, -2.070318932190E-04),
         (40, 1.792461334664E+01, 8.743920332081E-01, -5.567361123058E-02,  6.277731764683E-04),
         (54, 5.639011190988E+01, -2.010520359035E+00, 1.644919857549E-02,  2.674976141766E-05)]
    h = np.zeros_like(x)
    for x_max, a0, a1, a2, a3 in c[::-1]:
        h = np.where(x<=x_max, a0 + a1*x + a2*x**2 + a3*x**3, h)
    return np.clip(np.where(x>=54, 0, h), 0, 28)/28

def two_sided_weights(n, first, last):
    # Vinokur 1983: n cells in [0,1] with the size 'first' of the first and 'last' of the last cell (approximately)
    A, B = np.sqrt(last/first), 1/(n*np.sqrt(first*last))
    lo, hi = 1e-6, 50.
    for _ in range(100): # sinh(d)/d = B
        d = 0.5*(lo+hi)
        lo, hi = (d, hi) if np.sinh(d)/d<B else (lo, d)
    s = np.arange(n+1)/n
    u = 0.5*(1 + np.tanh(d*(s-0.5))/np.tanh(0.5*d))
    return u/(A + (1-A)*u)

def make_hill_grid(res_x, res_y, res_z, y_first, y_last, dtype=torch.float32):
    x = np.linspace(0, LENGTH, res_x+1)
    h = hill_height(x)
    # the wall-normal size of the first cells is the same everywhere, as size relative to the local height of the channel
    y = np.stack([h_i + (HEIGHT-h_i)*two_sided_weights(res_y, y_first/(HEIGHT-h_i), y_last/(HEIGHT-h_i)) for h_i in h], axis=1)
    grid = torch.from_numpy(np.stack([np.broadcast_to(x, y.shape), y])[None].copy()).to(dtype)
    return shapes.extrude_grid_z(grid, res_z, start_z=0, end_z=DEPTH)

def makePeriodicHillSetup(res_x, res_y, res_z, Re, y_first, y_last, noise=0.2, dtype=torch.float32):
    viscosity = torch.tensor([1/Re], dtype=dtype, device=cpu_device)
    domain = PISOtorch.Domain(3, viscosity, passiveScalarChannels=0, name="DomainPeriodicHill", device=cuda_device, dtype=dtype)
    grid = make_hill_grid(res_x, res_y, res_z, y_first, y_last, dtype=dtype)
    block = domain.CreateBlock(vertexCoordinates=grid.to(cuda_device).contiguous(), name="BlockHill")
    block.CloseBoundary("-y") # also closes +y, as they are connected via the default periodic boundary
    domain.PrepareSolve()
    # initial velocity: parabolic profiles with the correct flow rate at every x, and random noise
    x, y, z = block.getCellCoordinates()[0].double().cpu()
    h = torch.from_numpy(hill_height(x.numpy()))
    H = HEIGHT-h
    eta = (y-h)/H
    shape = 1.5*(1-(2*eta-1)**2)
    dhdx = torch.from_numpy((hill_height((x.numpy()+1e-3)%LENGTH) - hill_height((x.numpy()-1e-3)%LENGTH))/2e-3)
    u = CREST_GAP/H*shape
    rng = torch.Generator().manual_seed(0)
    coarse = torch.randn(1, 3, max(4, res_z//4), max(4, res_y//4), max(4, res_x//4), generator=rng, dtype=torch.float64) # with a few cells per wave length
    noise = noise*torch.nn.functional.interpolate(coarse, size=(res_z, res_y, res_x), mode="trilinear")[0]*(4*eta*(1-eta))
    velocity = torch.stack([u, u*dhdx*(1-eta), torch.zeros_like(u)]) + noise
    block.setVelocity(velocity[None].to(cuda_device).to(dtype).contiguous())
    domain.UpdateDomainData()
    return domain


PROFILE_X = [0.05, 0.5, 1, 2, 3, 4, 5, 6, 7, 8]

def get_hill_results(domain, stats, les, wall_stress):
    # mean fields [y,x] and the separation and reattachment position
    R = stats.results()[0]
    c = domain.getBlock(0).getCellCoordinates()[0,:2,0].double().cpu().numpy()
    tau = wall_stress.cpu().numpy() # mean stream-wise wall shear stress at the bottom
    x = c[0,0]
    crossings = [x[i] + (x[i+1]-x[i])*tau[i]/(tau[i]-tau[i+1]) for i in range(len(x)-1) if tau[i]*tau[i+1]<0]
    down = [x_c for x_c in crossings if x_c<2]
    up = [x_c for x_c in crossings if 2<=x_c<7]
    return {"x": c[0], "y": c[1], "U": R["U"], "P": R["P"], "R": R["R"], "nut/nu": R["nut"]/float(domain.viscosity), "tau_wall": tau,
        "x_S": down[0] if down else np.nan, "x_R": up[-1] if up else np.nan, "averaging_time": stats.time}

def interpolate_profile(results, field, x):
    # field [y,x] at the position x. returns the wall-normal coordinate and the profile
    xs = results["x"][0]
    i = int(np.clip(np.searchsorted(xs, x)-1, 0, len(xs)-2))
    t = (x-xs[i])/(xs[i+1]-xs[i])
    y = results["y"]
    return y[:,i]*(1-t)+y[:,i+1]*t, field[:,i]*(1-t)+field[:,i+1]*t

def load_hill_reference(Re, index, path="./data/les/hill"):
    # index: 1...10 for the positions PROFILE_X. Columns y, U, V, uu, vv, uv, k
    names = {10595: "UFR3-30_C_10595_data_MB-%03d.dat", 5600: "UFR3-30_C_5600_data_MB-%03d.dat", 2800: "UFR3-30_C_2800_data_MB-%03d.dat"}
    try: return np.loadtxt(os.path.join(path, names[Re]%index), comments="#")
    except (OSError, KeyError): return None

def plot_hill_profiles(results, Re, path):
    # results: dict of name -> output of get_hill_results()
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(4, 1, figsize=(13, 17), sharex=True)
    xh = np.linspace(0, LENGTH, 500)
    get = [lambda r: r["U"][0], lambda r: r["R"][0], lambda r: r["R"][1], lambda r: r["R"][3]]
    for a, g, col, scale, title in zip(ax, get, (1, 3, 4, 5), (0.7, 7, 12, 15), ("U", "<u'u'>", "<v'v'>", "<u'v'>")):
        a.fill_between(xh, 0, hill_height(xh), color="0.85")
        for i, x in enumerate(PROFILE_X):
            ref = load_hill_reference(Re, i+1)
            if ref is not None: a.plot(x + scale*ref[:,col], ref[:,0], "k", lw=1.2, label=None if i else "reference")
            for j, (name, r) in enumerate(results.items()):
                y, q = interpolate_profile(r, g(r), x)
                a.plot(x + scale*q, y, "C%d"%j, lw=1, label=None if i else "%s, x_S %.02f, x_R %.02f"%(name, r["x_S"], r["x_R"]))
        a.set_ylabel("y/h"); a.set_title("x/h + %g %s"%(scale, title), fontsize=10); a.set_ylim(0, HEIGHT)
    ax[0].legend(fontsize=8, loc="upper right"); ax[-1].set_xlabel("x/h")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


RUN_ID = 0

def les_periodic_hill_sample(log_dir, name, iterations=60, time_step=5., res_x=128, res_y=72, res_z=64, Re=10595, y_first=0.006, y_last=0.012, start_statistics=90.,
        model="WALE", model_args={}, time_scheme="BDF2", pressure_predictor=True, adaptive_CFL=0.5, pressure_tol=1e-7, non_ortho_steps=1,
        checkpoint_path=None, max_wall_time=None, dp=False, frame_fn=None, STOP_FN=lambda: False):
    # iterations, time_step: number of outputs and the time between them in units of h/Ub, the flow through time is 9. The time steps of the simulation are set from the CFL number.
    # y_first, y_last: height of the first cells at the bottom and top wall
    # frame_fn: function (domain, total_time), called after every step
    global RUN_ID
    if STOP_FN(): return
    LOG = get_logger("LESHill")
    dtype = torch.float64 if dp else torch.float32
    log_dir = os.path.join(log_dir, "%04d_les_hill_%s"%(RUN_ID, name))
    LOG.info("LES periodic hill #%d '%s' with resolution %dx%dx%d, Re %.0f, SGS model %s %s, %s with CFL %.02f", RUN_ID, name, res_x, res_y, res_z, Re, model, model_args, time_scheme, adaptive_CFL)

    domain = makePeriodicHillSetup(res_x, res_y, res_z, Re, y_first, y_last, dtype=dtype)
    # the flow rate per depth Ub*CREST_GAP is the same for all x
    volume = float(domain.getBlock(0).getCellSizes().double().sum())
    force = MeanVelocityForce(domain, [CREST_GAP*LENGTH*DEPTH/volume, 0, 0], initial_force=0.01)
    les = LESModel(domain, model=model, force=force, **model_args)
    stats = FlowStatistics(domain, les, mean_axes=(2,), start_time=start_statistics)

    bottom = [b for b in les.walls if b["face"]==2][0]
    bottom_dy = les.geometry.wall_normal_distance(bottom)
    tangent = torch.stack([bottom["normal"][:,1], -bottom["normal"][:,0]], dim=1)
    tangent = tangent*torch.sign(tangent[:,:1])
    def wall_stress(domain): # mean over the span, for every x
        u = domain.getBlock(0).velocity[0,:2].reshape(2, -1).T[bottom["cells"]]
        nu = 1/Re + les.nut[bottom["cells"]]
        return (nu*(u*tangent).sum(1)/bottom_dy).reshape(res_z, res_x).mean(0).double()
    wall = {"sum": torch.zeros(res_x, dtype=torch.float64, device=cuda_device)}
    class WallStress:
        state_dict = lambda self: {"sum": wall["sum"].cpu()}
        def load_state_dict(self, state): wall["sum"] = state["sum"].to(cuda_device)
        def record(self, domain, time_step, total_time, **kwargs):
            if total_time>=start_statistics: wall["sum"] += wall_stress(domain)*float(time_step)
    wall_record = WallStress()
    series = TimeSeries(lambda domain: (force.last[0], force.force))
    post = [stats.record, wall_record.record, series.record]
    if frame_fn is not None: post.append(lambda domain, time_step, total_time, **kwargs: frame_fn(domain, total_time+float(time_step)))

    sim = PISOtorch_simulation.Simulation(domain=domain, prep_fn={"PRE": les.update, "POST": post},
            time_scheme=time_scheme, pressure_predictor=pressure_predictor,
            substeps="ADAPTIVE", adaptive_CFL=adaptive_CFL, time_step=time_step, corrector_steps=2,
            advection_tol=1e-6, pressure_tol=pressure_tol, pressure_return_best_result=True,
            advect_non_ortho_steps=1, pressure_non_ortho_steps=non_ortho_steps, non_orthogonal=True,
            log_interval=1, log_images=False, norm_vel=True, log_dir=log_dir, stop_fn=STOP_FN)

    checkpoint = Checkpoint(checkpoint_path, sim, max_wall_time, stats=stats, series=series, force=force, wall=wall_record) if checkpoint_path else None
    if checkpoint and checkpoint.load():
        LOG.info("Continue from t=%.01f", sim.total_time)
    else:
        sim.make_divergence_free()
    sim.stop_fn = lambda: STOP_FN() or (checkpoint is not None and checkpoint.should_stop)

    result = {}
    def log_fn(domain, it, **kwargs):
        LOG.info("t=%.01f: bulk velocity %.04f, force %.05f, mean/max nu_t/nu %.02f/%.02f, mean time step %.02e",
                 sim.total_time, force.last[0]*volume/(CREST_GAP*LENGTH*DEPTH), series.mean(sim.total_time-time_step)[1], les.nut.mean()*Re, les.nut.max()*Re, series.array[-20:,1].mean())
        if stats.time>0:
            result.update(get_hill_results(domain, stats, les, wall["sum"]/stats.time))
            result["history"] = series.array
            LOG.info("mean separation at x=%.03f, reattachment at x=%.03f", result["x_S"], result["x_R"])
            np.savez(os.path.join(log_dir, "results.npz"), **result)
        if checkpoint: checkpoint.save()
    sim.log_fn = log_fn

    sim.run(iterations - int(round(sim.total_time/time_step)), log_domain=False)

    if result: plot_hill_profiles({name: result}, Re, os.path.join(log_dir, "profiles.png"))
    RUN_ID += 1
    return result


if __name__=="__main__":
    # create a new directory <time-step>_<name> in ./test_runs to use as base output directory
    run_dir = setup_run("./test_runs", name="les-periodic-hill-sample")
    LOG = get_logger("Main")
    stop_handler = PISOtorch_simulation.StopHandler(LOG)
    stop_handler.register_signal()

    les_periodic_hill_sample(run_dir, name="Re10595_WALE", Re=10595, model="WALE", STOP_FN=stop_handler)
    #les_periodic_hill_sample(run_dir, name="Re2800_WALE", Re=2800, res_x=128, res_y=72, res_z=64, y_first=0.012, y_last=0.02, model="WALE", STOP_FN=stop_handler)

    stop_handler.unregister_signal()
    close_logging()
