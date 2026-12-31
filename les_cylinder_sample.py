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
from lib.turbulence.les import LESModel
from lib.turbulence.statistics import FlowStatistics, TimeSeries
from lib.turbulence.checkpoint import Checkpoint
from lib.util.logging import setup_run, get_logger, close_logging # logging and output

# Large-eddy simulation (LES) of the flow around a circular cylinder at Re=3900. The boundary layer is laminar, the separated shear layers become turbulent and shed vortices.
# Two blocks form an O-grid around the cylinder, periodic in span-wise direction (z).
# Units: cylinder diameter D = 1 and inflow velocity U = 1. Re = U*D/nu
# References: Kravchenko & Moin 2000 (https://doi.org/10.1063/1.870318), Parnaudeau et al. 2008 (https://doi.org/10.1063/1.2957018)
#   length of the recirculation L_r/D 1.35 ... 1.51, Strouhal number 0.208 ... 0.21, drag coefficient 1.04, base pressure coefficient -0.94

def make_cylinder_grids(res_angle:int, res_r:int, r_first:float, r_out:float, wake_clustering:float=0.4, dtype=torch.float32):
    # returns the grids of the upstream and the downstream half. x goes clockwise around the cylinder, y from the cylinder to the outer boundary
    # res_angle: cells around the cylinder, has to be divisible by 4. The cells on the downstream side are smaller by the factor (1-wake_clustering)/(1+wake_clustering)
    assert res_angle%4==0
    # radial positions, geometric stretching
    lo, hi = 1.+1e-9, 2.
    for _ in range(200):
        s = 0.5*(lo+hi)
        lo, hi = (s, hi) if r_first*(s**res_r-1)/(s-1)<(r_out-0.5) else (lo, s)
    r = 0.5 + r_first*np.concatenate([[0], np.cumsum(s**np.arange(res_r))])
    r[-1] = r_out
    t = np.arange(res_angle+1)/res_angle # 0 at the bottom (-90 degree), 0.5 at the top
    # angle from the front stagnation point: monotonic with a smaller increment at the back
    phi = 2*np.pi*t
    phi = phi + wake_clustering*np.sin(phi) # d(phi)/dt ~ 1+c at the front (t=0), 1-c at the back
    angle = np.pi - phi # clockwise, starts at the front
    grid = np.stack([np.cos(angle)[None]*r[:,None], np.sin(angle)[None]*r[:,None]])[None]
    grid = torch.from_numpy(grid).to(dtype)
    # split at +-90 degree. As the grid starts at the front it has to be rotated
    quarter = [int(np.argmin(np.abs(phi-a))) for a in (np.pi/2, 3*np.pi/2)]
    front = torch.cat([grid[..., quarter[1]:-1], grid[..., :quarter[0]+1]], dim=-1)
    back = grid[..., quarter[0]:quarter[1]+1]
    return front.contiguous(), back.contiguous()

def makeCylinderSetup(res_angle, res_r, res_z, Re, depth, r_first, r_out, noise=0.05, dtype=torch.float32):
    viscosity = torch.tensor([1/Re], dtype=dtype, device=cpu_device)
    domain = PISOtorch.Domain(3, viscosity, passiveScalarChannels=0, name="DomainCylinder", device=cuda_device, dtype=dtype)
    grids = [shapes.extrude_grid_z(g, res_z, start_z=0, end_z=depth).to(cuda_device).contiguous() for g in make_cylinder_grids(res_angle, res_r, r_first, r_out, dtype=dtype)]
    front = domain.CreateBlock(vertexCoordinates=grids[0], name="BlockFront")
    back = domain.CreateBlock(vertexCoordinates=grids[1], name="BlockBack")
    inflow = torch.tensor([[1., 0, 0]], dtype=dtype, device=cuda_device)
    for block in (front, back):
        block.CloseBoundary("-y") # cylinder
        block.CloseBoundary("+y", inflow)
        block.MakePeriodic("z")
    front.ConnectBlock("+x", back, "-x", "-y", "-z")
    back.ConnectBlock("+x", front, "-x", "-y", "-z")
    outflow = back.getBoundary("+y")
    outflow.makeVelocityVarying()
    domain.PrepareSolve()

    rng = torch.Generator().manual_seed(0)
    for block in (front, back): # potential flow, with a smooth transition to zero at the cylinder, and noise
        x, y, z = block.getCellCoordinates()[0].double().cpu()
        r2 = x**2+y**2
        f = 1-torch.exp(-(torch.sqrt(r2)-0.5)/0.1)
        u = torch.stack([1-0.25*(x**2-y**2)/r2**2, -0.5*x*y/r2**2, torch.zeros_like(x)])*f
        n = torch.nn.functional.interpolate(torch.randn(1, 3, max(4, res_z//3), max(4, res_r//4), 24, generator=rng, dtype=torch.float64), size=x.shape, mode="trilinear")[0]
        u = u + noise*n*f*torch.exp(-(r2-0.25)/2)
        block.setVelocity(u[None].to(cuda_device).to(dtype).contiguous())
    PISOtorch_simulation.balance_boundary_fluxes(domain, [outflow])
    domain.UpdateDomainData()

    def update_outflow(domain, time_step, **kwargs):
        PISOtorch_simulation.update_advective_boundaries(domain, [outflow], inflow, time_step.cuda())
        domain.UpdateDomainData()
    return domain, update_outflow


def join_front_back(front, back):
    # joins fields [...,r,angle] of the blocks, the first and the last column are at the back
    h = back.shape[-1]//2
    return np.concatenate([back[...,h:], front, back[...,:h]], axis=-1)

def get_cylinder_results(domain, stats, les, series, start_statistics):
    R = stats.results()
    grid = [b.getCellCoordinates()[0,:2,0].double().cpu().numpy() for b in domain.getBlocks()]
    res = {"x": join_front_back(grid[0][0], grid[1][0]), "y": join_front_back(grid[0][1], grid[1][1]), "nut/nu": join_front_back(R[0]["nut"], R[1]["nut"])/float(domain.viscosity)}
    for k in ("U", "P", "R"): res[k] = join_front_back(R[0][k], R[1][k])
    # center line behind the cylinder: mean of the two cells next to it
    xc, uc = 0.5*(res["x"][:,0]+res["x"][:,-1]), 0.5*(res["U"][0][:,0]+res["U"][0][:,-1])
    i = np.nonzero((uc[:-1]<0) & (uc[1:]>=0))[0]
    res["x_center"], res["U_center"] = xc, uc
    res["L_r"] = float(xc[i[-1]] - uc[i[-1]]*(xc[i[-1]+1]-xc[i[-1]])/(uc[i[-1]+1]-uc[i[-1]]) - 0.5) if len(i) else np.nan # from the base of the cylinder
    # surface pressure over the angle from the front stagnation point. The reference pressure follows from the stagnation point, where C_p is 1 (+ 6/Re from viscosity)
    p, angle = res["P"][0], np.degrees(np.arctan2(res["y"][0], -res["x"][0]))
    p_front = p[np.argsort(np.abs(angle))[:2]].mean()
    res["angle"], res["C_p"] = angle, 1 + 2*(p-p_front)
    res["C_pb"] = float(res["C_p"][np.argsort(-np.abs(angle))[:2]].mean())
    # mean separation angle: the wall shear stress changes sign
    tangent = np.stack([res["y"][0], -res["x"][0]])/np.hypot(res["x"][0], res["y"][0]) # clockwise
    ut = (res["U"][:2,0]*tangent).sum(0)
    seps = []
    for side in (1, -1):
        s = np.argsort(side*angle); s = s[(side*angle[s]>20) & (side*angle[s]<140)]
        a, v = side*angle[s], side*ut[s]
        j = np.nonzero((v[:-1]>0) & (v[1:]<=0))[0]
        if len(j): seps.append(a[j[0]] + v[j[0]]*(a[j[0]+1]-a[j[0]])/(v[j[0]]-v[j[0]+1]))
    res["separation_angle"] = float(np.mean(seps)) if seps else np.nan
    h = series.array
    h = h[h[:,0]>=start_statistics]
    res["C_D"], res["C_L_rms"] = float(np.average(h[:,2], weights=h[:,1])), float(np.sqrt(np.average((h[:,3]-np.average(h[:,3], weights=h[:,1]))**2, weights=h[:,1])))
    res["St"] = strouhal_number(h[:,0], h[:,3])
    res["averaging_time"] = stats.time
    return res

def strouhal_number(t, cl):
    # peak of the lift spectrum, refined with zero padding
    if len(t)<100 or t[-1]-t[0]<10: return np.nan
    ti = np.linspace(t[0], t[-1], len(t))
    c = np.interp(ti, t, cl); c = (c-c.mean())*np.hanning(len(ti))
    f = np.fft.rfftfreq(16*len(ti), ti[1]-ti[0])
    s = np.abs(np.fft.rfft(c, 16*len(ti)))
    s[f<0.05] = 0
    return float(f[np.argmax(s)])

def plot_cylinder_results(results, path):
    # results: dict of name -> output of get_cylinder_results()
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for i, (name, r) in enumerate(results.items()):
        ax[0].plot(r["x_center"], r["U_center"], "C%d"%i, label="%s: L_r %.02f, St %.03f, C_D %.03f, -C_pb %.02f"%(name, r["L_r"], r["St"], r["C_D"], -r["C_pb"]))
        s = np.argsort(np.abs(r["angle"]))
        ax[1].plot(np.abs(r["angle"][s]), r["C_p"][s], "C%d"%i)
        h = r["history"]
        ax[2].plot(h[:,0], h[:,3], "C%d"%i, lw=0.8); ax[2].plot(h[:,0], h[:,2], "C%d"%i, lw=0.8, ls="--")
    ax[0].axhline(0, color="0.6", lw=0.6); ax[0].set_xlim(0.5, 6); ax[0].legend(fontsize=8)
    for a, x, y in zip(ax, ("x/D (center line)", "angle [degree]", "t U/D"), ("<u>/U", "C_p", "lift and drag (dashed) coefficient")): a.set_xlabel(x); a.set_ylabel(y); a.grid(alpha=0.3)
    ax[2].set_ylim(-1, 2)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


RUN_ID = 0

def les_cylinder_sample(log_dir, name, iterations=40, time_step=5., res_angle=160, res_r=120, res_z=48, Re=3900, depth=np.pi, r_first=0.003, r_out=15., start_statistics=50.,
        model="WALE", model_args={}, time_scheme="BDF2", pressure_predictor=True, adaptive_CFL=0.6, pressure_tol=1e-7,
        checkpoint_path=None, max_wall_time=None, dp=False, frame_fn=None, STOP_FN=lambda: False):
    # iterations, time_step: number of outputs and the time between them in units of D/U, the shedding period is about 4.8. The time steps of the simulation are set from the CFL number.
    # r_first: radial height of the first cells, r_out: radius of the outer boundary
    # frame_fn: function (domain, total_time), called after every step
    global RUN_ID
    if STOP_FN(): return
    LOG = get_logger("LESCylinder")
    dtype = torch.float64 if dp else torch.float32
    log_dir = os.path.join(log_dir, "%04d_les_cylinder_%s"%(RUN_ID, name))
    LOG.info("LES cylinder #%d '%s' with resolution %dx%dx%d, Re %.0f, SGS model %s %s, %s with CFL %.02f", RUN_ID, name, res_angle, res_r, res_z, Re, model, model_args, time_scheme, adaptive_CFL)

    domain, update_outflow = makeCylinderSetup(res_angle, res_r, res_z, Re, depth, r_first, r_out, dtype=dtype)
    les = LESModel(domain, model=model, **model_args)
    stats = FlowStatistics(domain, les, mean_axes=(2,), start_time=start_statistics)
    wall_dy = [les.geometry.wall_normal_distance(b) for b in les.walls]

    def forces(domain): # drag and lift coefficient
        p = les.geometry.flat([b.pressure for b in domain.getBlocks()])[:,0]
        u = les.geometry.flat([b.velocity for b in domain.getBlocks()])
        F = 0
        for b, dy in zip(les.walls, wall_dy):
            c, n = b["cells"], b["normal"] # points from the fluid into the cylinder
            ut = u[c] - (u[c]*n).sum(1, keepdim=True)*n
            F = F + ((p[c, None]*n + ((1/Re + les.nut[c])/dy)[:,None]*ut)*b["area"][:,None]).double().sum(0)
        F = F/(0.5*depth)
        return [float(F[0]), float(F[1])]
    series = TimeSeries(forces)
    post = [stats.record, series.record]
    if frame_fn is not None: post.append(lambda domain, time_step, total_time, **kwargs: frame_fn(domain, total_time+float(time_step)))

    sim = PISOtorch_simulation.Simulation(domain=domain, prep_fn={"PRE": [update_outflow, les.update], "POST": post},
            time_scheme=time_scheme, pressure_predictor=pressure_predictor,
            substeps="ADAPTIVE", adaptive_CFL=adaptive_CFL, time_step=time_step, corrector_steps=2,
            advection_tol=1e-6, pressure_tol=pressure_tol, pressure_return_best_result=True,
            advect_non_ortho_steps=1, pressure_non_ortho_steps=1, non_orthogonal=False, # the grid lines are orthogonal
            log_interval=1, log_images=False, norm_vel=True, log_dir=log_dir, stop_fn=STOP_FN)

    checkpoint = Checkpoint(checkpoint_path, sim, max_wall_time, stats=stats, series=series) if checkpoint_path else None
    if checkpoint and checkpoint.load():
        LOG.info("Continue from t=%.01f", sim.total_time)
    else:
        sim.make_divergence_free()
    sim.stop_fn = lambda: STOP_FN() or (checkpoint is not None and checkpoint.should_stop)

    result = {}
    def log_fn(domain, it, **kwargs):
        recent = series.array[-200:]
        LOG.info("t=%.01f: mean C_D %.03f, C_L %.03f...%.03f, mean/max nu_t/nu %.02f/%.02f, mean time step %.02e",
                 sim.total_time, recent[:,2].mean(), recent[:,3].min(), recent[:,3].max(), les.nut.mean()*Re, les.nut.max()*Re, recent[:,1].mean())
        if stats.time>0:
            result.update(get_cylinder_results(domain, stats, les, series, start_statistics))
            result["history"] = series.array
            LOG.info("averaged over %.0f D/U: L_r %.03f, St %.03f, C_D %.03f, C_L' %.03f, -C_pb %.03f, separation at %.01f degree",
                     stats.time, *(result[k] for k in ("L_r", "St", "C_D", "C_L_rms")), -result["C_pb"], result["separation_angle"])
            np.savez(os.path.join(log_dir, "results.npz"), **result)
        if checkpoint: checkpoint.save()
    sim.log_fn = log_fn

    sim.run(iterations - int(round(sim.total_time/time_step)), log_domain=False)

    if result: plot_cylinder_results({name: result}, os.path.join(log_dir, "results.png"))
    RUN_ID += 1
    return result


if __name__=="__main__":
    # create a new directory <time-step>_<name> in ./test_runs to use as base output directory
    run_dir = setup_run("./test_runs", name="les-cylinder-sample")
    LOG = get_logger("Main")
    stop_handler = PISOtorch_simulation.StopHandler(LOG)
    stop_handler.register_signal()

    les_cylinder_sample(run_dir, name="Re3900_WALE", Re=3900, model="WALE", STOP_FN=stop_handler)

    stop_handler.unregister_signal()
    close_logging()
