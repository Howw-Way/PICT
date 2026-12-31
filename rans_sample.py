import os
from lib.util.logging import setup_run, get_logger, close_logging

import numpy as np


if __name__=="__main__":
    from lib.util.GPU_info import get_available_GPU_id
    cudaID = None #str, to set a fixed GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = cudaID or str(get_available_GPU_id(active_mem_threshold=0.8, default=None))


import torch
import PISOtorch # domain data structures and core PISO functions. check /extensions/PISOtorch.cpp to see what is available
import PISOtorch_simulation # uses core PISO functions to make full simulation steps
import lib.data.shapes as shapes
from lib.turbulence.rans import KEpsilon, KOmega, KOmegaSST, LaunderSharmaKE, Wall, Inlet, Outlet, inlet_turbulence
from backward_facing_step_sample import make_BFS_grids

# PISOtorch is only implemented for GPU

assert torch.cuda.is_available()
cuda_device = torch.device("cuda")
cpu_device = torch.device("cpu")

# Reynolds-averaged (RANS) simulations with two-equation turbulence models.
# The flow is the mean flow, all turbulence is modelled by an eddy viscosity. Both samples run until the mean flow is steady.
# To use a model:
# - create it for the prepared domain, with a boundary condition for every fixed boundary and initial values for k and epsilon or omega
# - register it with the prep_fn of the simulation, and pass model.simulation_args to the simulation
# The model then sets the viscosities and velocity sources of the domain, solves the turbulence equations after each PISO step, and is available for evaluation.

MODELS = {"k-epsilon": KEpsilon, "k-omega": KOmega, "k-omega-SST": KOmegaSST, "Launder-Sharma": LaunderSharmaKE}

def make_simulation(domain, model, prep_fn, time_step, **kwargs):
    return PISOtorch_simulation.Simulation(domain=domain, prep_fn=model.register(prep_fn), time_step=time_step, substeps=1, corrector_steps=2,
        # use u*grad(u) in the momentum equation, the interpolated face fluxes are not exactly divergence-free
        velocity_advection_non_conservative=True,
        # speed up the pressure solve on stretched grids and when approaching the steady state
        pressure_diagonal_scaling=True, pressure_reuse_last_step=True, pressure_tol=1e-7, advection_tol=1e-9,
        non_orthogonal=not model.geometry.is_orthogonal, **model.simulation_args, **kwargs)

def run_to_steady_state(sim, model, max_steps, tol=1e-4, log_interval=200):
    # returns True if the velocity changes by less than tol (per unit of time)
    LOG = get_logger("RANS")
    time_step = torch.tensor([sim.time_step], dtype=sim.domain.getDtype(), device=cpu_device)
    last_velocity = model.geometry.velocity()
    with torch.no_grad():
        for step in range(log_interval, max_steps+1, log_interval):
            if not sim._PISO_split_step(log_interval, time_step) or sim.stop_fn():
                return False
            velocity = model.geometry.velocity()
            change = (velocity-last_velocity).norm(dim=-1).max().item()/(log_interval*sim.time_step)
            last_velocity = velocity
            LOG.info("step %d: max. change of velocity %.02e, max. k %.02e, max. eddy viscosity ratio %.01f", step, change, model.k.max(), model.nut.max()/model.nu)
            if change<tol:
                return True
    return False

def plot_fields(model, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    blocks = model.domain.getBlocks()
    fields = {"streamwise velocity": [b.velocity[:,:1] for b in blocks], **model.fields()}
    fig, axes = plt.subplots(len(fields), 1, figsize=(12, 2.2*len(fields)), constrained_layout=True)
    for ax, (name, data) in zip(axes, fields.items()):
        vmax = max(torch.quantile(d.double().flatten(), 0.999).item() for d in data) # epsilon and omega are very large at walls
        vmin = min(d.min().item() for d in data)
        for block, d in zip(blocks, data):
            grid = block.vertexCoordinates[0].cpu().numpy()
            im = ax.pcolormesh(grid[0], grid[1], d[0,0].cpu().numpy(), vmin=vmin, vmax=vmax)
        ax.set_aspect("equal")
        ax.set_title(name)
        fig.colorbar(im, ax=ax)
    fig.savefig(path)
    plt.close(fig)

def channel_sample(log_dir, name, model_name="k-omega-SST", Re_tau=395, res_y=96, resolve_walls=True, time_step=0.01, max_steps=6000, STOP_FN=lambda: False):
    # Fully developed turbulent flow between two plates, driven by a constant force. Normalized with the friction velocity and the half-height of the channel.
    # resolve_walls: the first cell center is at y+=0.3, otherwise a uniform grid with wall functions. The latter needs y+ = Re_tau/res_y > 30.
    LOG = get_logger("RANSchannel")
    dtype = torch.float64
    viscosity = 1/Re_tau
    if resolve_walls:
        # geometric growth from both walls
        half = res_y//2
        growth = 1.05
        for _ in range(100): # cell size at the wall is 0.6 viscosity
            growth = (1 + (growth-1)/(0.6*viscosity))**(1/half)
        y = (growth**np.arange(half+1)-1)/(growth**half-1)
        y = np.concatenate([y, 2-y[-2::-1]])
    else:
        y = np.linspace(0, 2, res_y+1)
    grid = torch.tensor(np.stack(np.meshgrid(np.linspace(0, 1, 5), y))[None], dtype=dtype, device=cuda_device).contiguous()

    domain = PISOtorch.Domain(2, torch.tensor([viscosity], dtype=dtype), name="RANSchannel", dtype=dtype, device=cuda_device, passiveScalarChannels=0)
    block = domain.CreateBlock(vertexCoordinates=grid, name="Block")
    block.CloseAllBoundaries()
    block.MakePeriodic("x")
    domain.PrepareSolve()

    wall = Wall("resolved" if resolve_walls else "wall_function")
    k, omega = 2.5, 150
    model = MODELS[model_name](domain, {(0,"-y"): wall, (0,"+y"): wall}, k, 0.09*k*omega if model_name in ("k-epsilon", "Launder-Sharma") else omega,
        forcing=[torch.tensor([[1.0, 0.0]], dtype=dtype, device=cuda_device)]) # the wall shear stress is 1

    # start from the log law
    y_plus = model.geometry.wall_distance/viscosity
    velocity = torch.zeros_like(block.velocity)
    velocity[:,0] = torch.minimum(y_plus, torch.log(1+y_plus)/0.41 + 5.2).reshape(velocity[0,0].shape)
    block.setVelocity(velocity.contiguous())
    domain.UpdateDomainData()

    sim = make_simulation(domain, model, {}, time_step, stop_fn=STOP_FN)
    converged = run_to_steady_state(sim, model, max_steps)
    u = block.velocity[0,0,:,0].cpu().numpy()
    y_plus = y_plus.reshape(velocity[0,0].shape)[:,0].cpu().numpy()
    LOG.info("%s %s after %d steps: bulk velocity %.02f, centerline velocity %.02f", name, "converged" if converged else "stopped", sim.total_step, np.sum(u*np.diff(y))/2, np.max(u))
    np.savetxt(os.path.join(log_dir, "channel_%s.txt"%(name,)), np.stack([y_plus, u, model.k.reshape(velocity[0,0].shape)[:,0].cpu().numpy()], 1)[:res_y//2], header="y+ u+ k+")

def backward_facing_step_RANS_sample(log_dir, name, model_name="k-epsilon", res_scale=16, Re=25400, time_step=0.02, max_steps=10000, STOP_FN=lambda: False):
    # Turbulent flow over a backward-facing step that doubles the height of the channel, with wall functions. Normalized with the step height and inflow velocity.
    # Conditions of the well known 'pitzDaily' tutorial of OpenFOAM (after the experiment of Pitz and Daily, 1983), but without the nozzle at the outlet.
    LOG = get_logger("RANSstep")
    dtype = torch.float64
    grids = make_BFS_grids(h=1, s=1, l=1, L=12, buffer_length=2, res_l=res_scale, res_L=8*res_scale, res_y=4*res_scale, res_buffer=res_scale, ratio=(8,3), dtype=dtype)
    domain = PISOtorch.Domain(2, torch.tensor([1/Re], dtype=dtype), name="RANSstep", dtype=dtype, device=cuda_device, passiveScalarChannels=0)
    blocks = [domain.CreateBlock(vertexCoordinates=grid.to(cuda_device), name=n) for grid, n in zip(grids, ["Inflow", "Top", "Bottom", "OutflowTop", "OutflowBottom"])]
    for block in blocks:
        block.CloseAllBoundaries()
    inflow, top, bottom, out_top, out_bottom = blocks
    inflow.ConnectBlock("+x", top, "-x", "-y")
    top.ConnectBlock("-y", bottom, "+y", "-x")
    top.ConnectBlock("+x", out_top, "-x", "-y")
    bottom.ConnectBlock("+x", out_bottom, "-x", "-y")
    out_top.ConnectBlock("-y", out_bottom, "+y", "-x")

    # uniform inflow, the outflow is advected with half of the velocity
    def set_velocity(bound, velocity, res):
        bound.setVelocity(torch.tensor([[velocity, 0.0]], dtype=dtype, device=cuda_device).reshape(1,2,1,1).repeat(1,1,res,1).contiguous())
    set_velocity(inflow.getBoundary("-x"), 1.0, inflow.getSizes().y)
    out_bounds = [b.getBoundary("+x") for b in (out_top, out_bottom)]
    for block, bound in zip((out_top, out_bottom), out_bounds):
        set_velocity(bound, 0.5, block.getSizes().y)
    domain.PrepareSolve()
    def update_outflow(domain, time_step, **kwargs):
        PISOtorch_simulation.update_advective_boundaries(domain, out_bounds, torch.tensor([[0.5, 0.0]], dtype=dtype, device=cuda_device), time_step.cuda(), tol=1e-9)

    # 5% turbulence intensity, mixing length of 10% of the inflow height
    k, epsilon, omega = inlet_turbulence(velocity=1.0, intensity=0.05, length=0.1)
    boundaries = {(0,"-x"): Inlet(k=k, epsilon=epsilon, omega=omega), (3,"+x"): Outlet(), (4,"+x"): Outlet()}
    for wall in [(0,"-y"), (0,"+y"), (1,"+y"), (2,"-x"), (2,"-y"), (3,"+y"), (4,"-y")]:
        boundaries[wall] = Wall()
    model = MODELS[model_name](domain, boundaries, k, epsilon if model_name=="k-epsilon" else omega)

    sim = make_simulation(domain, model, {"PRE": update_outflow}, time_step, stop_fn=STOP_FN)
    sim.make_divergence_free(max_iter=5000)
    converged = run_to_steady_state(sim, model, max_steps)

    # reattachment: the wall shear stress behind the step changes its sign
    wall = next(w for w in model.wall_shear_stress() if w["block"]==2 and w["face"]==2)
    x, stress = (wall["center"][:,0]-1).cpu().numpy(), wall["stress"][:,0].cpu().numpy()
    i = np.nonzero((stress[:-1]<0) & (stress[1:]>=0))[0]
    LOG.info("%s %s after %d steps, y+ at the lower wall %.01f to %.01f, reattachment at x/H = %s", name, "converged" if converged else "stopped", sim.total_step,
        wall["y_plus"].min(), wall["y_plus"].max(), [round(float(x[j]-stress[j]*(x[j+1]-x[j])/(stress[j+1]-stress[j])), 2) for j in i])
    plot_fields(model, os.path.join(log_dir, "step_%s.png"%(name,)))


if __name__=="__main__":
    # create a new directory <time-step>_<name> in ./test_runs to use as base output directory
    run_dir = setup_run("./test_runs",
        name="RANS-sample"
    )
    LOG = get_logger("Main")
    stop_handler = PISOtorch_simulation.StopHandler(LOG)
    stop_handler.register_signal()

    channel_sample(run_dir, name="SST", model_name="k-omega-SST", STOP_FN=stop_handler)
    channel_sample(run_dir, name="k-epsilon_wall-functions", model_name="k-epsilon", res_y=12, resolve_walls=False, STOP_FN=stop_handler)
    #channel_sample(run_dir, name="Launder-Sharma", model_name="Launder-Sharma", STOP_FN=stop_handler)

    backward_facing_step_RANS_sample(run_dir, name="k-epsilon", model_name="k-epsilon", STOP_FN=stop_handler)
    #backward_facing_step_RANS_sample(run_dir, name="SST", model_name="k-omega-SST", STOP_FN=stop_handler)

    stop_handler.unregister_signal()
    close_logging()
