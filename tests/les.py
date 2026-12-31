# tests for LES: SGS models, variable viscosity diffusion on non-orthogonal grids, BDF2 time integration

import numpy as np
import torch
import PISOtorch
import PISOtorch_simulation
from lib.util.logging import get_logger
from lib.turbulence.les import LESModel, MeanVelocityForce, smagorinsky, wale, sigma, vreman, singular_values_3

LOG = get_logger("test_les")
cuda_device = torch.device("cuda")
cpu_device = torch.device("cpu")
DTYPE = torch.float64
NON_ORTHO_FLAGS = 16 | 1 | 8 # as in PISOtorch_simulation

def make_box(res, size, skew=0.0, viscosity=1.0, blocks=1, dtype=DTYPE, walls=False):
    """periodic (or closed in y) box, sinusoidally skewed in the x-y-plane, optionally split into 2 connected blocks in x. blocks="rotated": the axes of the second block are x'=y, y'=-x (3D only)"""
    ax = [torch.linspace(0, 1, n+1, dtype=dtype) for n in res]
    if len(res)==3:
        Z, Y, X = torch.meshgrid(ax[2], ax[1], ax[0], indexing="ij")
    else:
        Y, X = torch.meshgrid(ax[1], ax[0], indexing="ij")
    grid = [size[0]*(X + skew*0.1*torch.sin(2*np.pi*Y)), size[1]*(Y + skew*0.1*torch.sin(2*np.pi*X))]
    if len(res)==3: grid.append(size[2]*Z)
    grid = torch.stack(grid)[None].to(cuda_device)
    domain = PISOtorch.Domain(len(res), torch.tensor([viscosity], dtype=dtype), passiveScalarChannels=0, name="TestDomain", device=cuda_device, dtype=dtype)
    if blocks==1:
        domain.CreateBlock(vertexCoordinates=grid.contiguous(), name="Block0")
    elif blocks=="rotated":
        half = res[0]//2
        b = [domain.CreateBlock(vertexCoordinates=grid[..., :half+1].contiguous(), name="Block0"), domain.CreateBlock(vertexCoordinates=grid[..., half:].transpose(-1, -2).flip(-2).contiguous(), name="Block1")]
        b[0].ConnectBlock("+x", b[1], "+y", "-x", "-z")
        b[1].ConnectBlock("-y", b[0], "-x", "-z", "-y")
        b[1].MakePeriodic("x")
    else:
        half = res[0]//2
        b = [domain.CreateBlock(vertexCoordinates=grid[..., :half+1].contiguous(), name="Block0"), domain.CreateBlock(vertexCoordinates=grid[..., half:].contiguous(), name="Block1")]
        b[0].ConnectBlock("+x", b[1], "-x", "-y", "-z") if len(res)==3 else b[0].ConnectBlock("+x", b[1], "-x", "-y")
        b[1].ConnectBlock("+x", b[0], "-x", "-y", "-z") if len(res)==3 else b[1].ConnectBlock("+x", b[0], "-x", "-y")
    if walls:
        for block in domain.getBlocks(): block.CloseBoundary("-y")
    domain.PrepareSolve()
    return domain

def set_velocity(domain, fn):
    for block in domain.getBlocks():
        block.setVelocity(torch.stack(fn(block.getCellCoordinates()[0]))[None].contiguous())
    domain.UpdateDomainData()

def csr_mul(C, x):
    row = C.row.long()
    r = torch.repeat_interleave(torch.arange(len(row)-1, device=x.device), row[1:]-row[:-1])
    return torch.zeros(len(row)-1, dtype=x.dtype, device=x.device).index_add_(0, r, C.value*x[C.index.long()])

def rel_err(a, b): return float((a-b).norm()/b.norm())

def check(name, value, limit):
    LOG.info("%s: %.3e (limit %.1e)", name, value, limit)
    if not value<limit: raise ValueError("%s is %.3e, larger than %.1e"%(name, value, limit))

def test_models(**kwargs):
    torch.manual_seed(0)
    G = torch.randn(5000, 3, 3, dtype=DTYPE)
    G = G - torch.eye(3, dtype=DTYPE)*(torch.diagonal(G, dim1=1, dim2=2).sum(1)/3)[:, None, None]
    s = torch.linalg.svdvals(G)
    check("sigma singular values", max(float((a-s[:, i]).abs().max()) for i, a in enumerate(singular_values_3(G))), 1e-6)
    # against loops over the components from the papers
    g = G[0].numpy(); S = 0.5*(g+g.T); g2 = g@g; Sd = 0.5*(g2+g2.T) - np.eye(3)*np.trace(g2)/3
    check("Smagorinsky", abs(float(smagorinsky(G[:1], 0.1, C=0.17)) - (0.17*0.1)**2*np.sqrt(2*np.sum(S*S))), 1e-12)
    check("WALE", abs(float(wale(G[:1], 0.1, C=0.5)) - 0.05**2*np.sum(Sd*Sd)**1.5/(np.sum(S*S)**2.5 + np.sum(Sd*Sd)**1.25)), 1e-12)
    a = g.T; b = 0.01*a.T@a # alpha_ij = du_j/dx_i, beta_ij = delta^2 alpha_mi alpha_mj
    B = b[0,0]*b[1,1]-b[0,1]**2 + b[0,0]*b[2,2]-b[0,2]**2 + b[1,1]*b[2,2]-b[1,2]**2
    check("Vreman", abs(float(vreman(G[:1], 0.1, C=0.07)) - 0.07*np.sqrt(B/np.sum(a*a))), 1e-12)
    shear = torch.zeros(1, 3, 3, dtype=DTYPE); shear[0, 0, 1] = 2
    rotation = torch.zeros(1, 3, 3, dtype=DTYPE); rotation[0, 0, 1] = 2; rotation[0, 1, 0] = -2
    check("WALE in pure shear", float(wale(shear, 1.)), 1e-10)
    for name, g in {"shear": shear, "rotation": rotation}.items(): check("sigma in "+name, float(sigma(g, 1.)), 1e-6)

def test_filter_width(**kwargs):
    # nu_t = (C delta)^2 |du/dy| with delta = V^(1/3) on a grid with aspect ratio 4
    domain = make_box((16, 64, 16), (2*np.pi, np.pi/2, 2*np.pi))
    set_velocity(domain, lambda x: [torch.sin(4*x[1]), 0*x[0], 0*x[0]])
    nut = LESModel(domain, "SMAGORINSKY", coefficient=1.).compute_viscosity()
    ref = (2*np.pi/16*np.pi/2/64*2*np.pi/16)**(2/3)*torch.abs(4*torch.cos(4*domain.getBlock(0).getCellCoordinates()[0, 1])).reshape(-1)
    check("Smagorinsky viscosity on anisotropic cells", rel_err(nut, ref), 1e-2)

def _diffusion_errors(n, skew, blocks):
    # relative errors of the discrete diffusion for nu = 1 + nu_t, nu_t = 0.5 + 0.5 sin(x)cos(y) and a Taylor-Green vortex
    domain = make_box((n, n, 4), (2*np.pi, 2*np.pi, np.pi/4), skew=skew, blocks=blocks)
    g = LESModel(domain, "NONE").geometry
    x, y = g.centers[:, 0], g.centers[:, 1]
    s, c = torch.sin, torch.cos
    nut = 0.5 + 0.5*s(x)*c(y); nu = 1 + nut
    U = torch.stack([s(x)*c(y), -c(x)*s(y), 0*x], 1)
    grad_nu = torch.stack([0.5*c(x)*c(y), -0.5*s(x)*s(y), 0*x], 1)
    grad_u = torch.zeros(g.cells, 3, 3, dtype=DTYPE, device=cuda_device)
    grad_u[:, 0, 0], grad_u[:, 0, 1], grad_u[:, 1, 0], grad_u[:, 1, 1] = c(x)*c(y), -s(x)*s(y), s(x)*s(y), -c(x)*c(y)
    simple = -2*nu[:, None]*U + torch.einsum("cij,cj->ci", grad_u, grad_nu)
    transpose = torch.einsum("cji,cj->ci", grad_u, grad_nu)

    for block, v, u in zip(domain.getBlocks(), g.split(nu), g.split(U)):
        block.setViscosity(v); block.setVelocity(u)
    domain.UpdateDomainData()
    grad_numeric = LESModel.velocity_gradient(type("", (), {"domain": domain, "dims": 3})())
    T = g.transpose_stress(g.extend(nut), grad_numeric)
    # diffusion operator from the solver kernels. No advection as the velocity on the blocks is 0
    for block in domain.getBlocks(): block.setVelocity(torch.zeros_like(block.velocity))
    domain.setVelocityResult(U.T.reshape(-1).contiguous()); domain.UpdateDomainData()
    dt = torch.ones(1, dtype=DTYPE)
    PISOtorch.SetupAdvectionMatrix(domain, dt, NON_ORTHO_FLAGS)
    PISOtorch.SetupAdvectionVelocity(domain, dt, NON_ORTHO_FLAGS, False)
    predictor = torch.stack([domain.velocityRHS.reshape(3, -1)[i] - csr_mul(domain.C, U[:, i]) + U[:, i] for i in range(3)], 1)
    PISOtorch.SetupPressureMatrix(domain, dt, NON_ORTHO_FLAGS, False)
    PISOtorch.SetupPressureRHS(domain, dt, NON_ORTHO_FLAGS, False, timeStepNorm=False)
    corrector = (domain.pressureRHS.reshape(3, -1) - U.T).T*domain.A[:, None] + U
    return rel_err(predictor, simple), rel_err(corrector, simple), rel_err(T, transpose), rel_err(corrector + T, simple + transpose)

def test_variable_viscosity(skew, blocks, **kwargs):
    names = ("predictor div(nu grad u)", "corrector div(nu grad u)", "div(nu_t grad(u)^T)", "full stress")
    coarse, fine = _diffusion_errors(24, skew, blocks), _diffusion_errors(48, skew, blocks)
    for name, c, f in zip(names, coarse, fine):
        check(name, f, 5e-2)
        check(name+", inverse convergence order", 1/np.log2(c/f), 1/1.7)

def test_time_scheme(**kwargs):
    # 2D Taylor-Green vortex on a mean flow
    def run(steps, scheme, corrector_steps=2, scalar=False):
        domain = make_box((24, 24), (2*np.pi, 2*np.pi), viscosity=0.01)
        set_velocity(domain, lambda x: [1+torch.sin(x[0])*torch.cos(x[1]), 1-torch.cos(x[0])*torch.sin(x[1])])
        sim = PISOtorch_simulation.Simulation(domain=domain, time_scheme=scheme, pressure_predictor=True, corrector_steps=corrector_steps,
            advection_tol=1e-9, pressure_tol=1e-9, log_images=False)
        half = steps//2 # non-uniform time steps
        sim._PISO_split_step(half, torch.tensor([0.4*0.5/half], dtype=DTYPE))
        sim._PISO_split_step(half, torch.tensor([0.6*0.5/half], dtype=DTYPE))
        return domain.getBlock(0).velocity.clone()
    ref = run(128, "BDF2", 3)
    for scheme, order in {"EULER": 0.85, "BDF2": 1.6}.items():
        errors = [rel_err(run(steps, scheme), ref) for steps in (6, 12, 24)]
        LOG.info("%s temporal errors %s", scheme, errors)
        check("%s inverse temporal order"%scheme, 1/np.log2(errors[0]/errors[1]), 1/order)

def test_restart(**kwargs):
    # state_dict: 4+4 steps in a new simulation have to be the same as 8 steps
    def make():
        domain = make_box((16, 16), (2*np.pi, 2*np.pi), viscosity=0.01, walls=True)
        set_velocity(domain, lambda x: [torch.sin(x[0])*torch.cos(x[1])*torch.sin(x[1]/2)**2, -torch.cos(x[0])*torch.sin(x[1])*torch.sin(x[1]/2)**2])
        sim = PISOtorch_simulation.Simulation(domain=domain, time_scheme="BDF2", pressure_predictor=True, incremental_pressure=True, advection_tol=1e-11, pressure_tol=1e-11, log_images=False)
        return domain, sim
    dt = torch.tensor([0.1], dtype=DTYPE)
    domain, sim = make()
    sim._PISO_split_step(4, dt); state = sim.state_dict(); sim._PISO_split_step(4, dt)
    domain2, sim2 = make()
    sim2.load_state_dict(state); sim2._PISO_split_step(4, dt)
    check("difference after restart", rel_err(domain2.getBlock(0).velocity, domain.getBlock(0).velocity), 1e-8)
    check("time after restart", abs(sim2.total_time-sim.total_time), 1e-10)

def test_incremental_pressure(skew, blocks, **kwargs):
    # inviscid vortices with a mean flow: without incremental pressure the smoothing of the pressure dissipates energy and leaves a divergence
    res = {}
    for incremental in (False, True):
        domain = make_box((24, 24, 4), (2*np.pi, 2*np.pi, np.pi/3), skew=skew, blocks=blocks, viscosity=0.)
        s, c = torch.sin, torch.cos
        set_velocity(domain, lambda x: [1+s(2*x[0])*c(3*x[1])*3, 0.5-c(2*x[0])*s(3*x[1])*2, 0*x[0]])
        sim = PISOtorch_simulation.Simulation(domain=domain, time_scheme="BDF2", pressure_predictor=True, incremental_pressure=incremental, advection_tol=1e-10, pressure_tol=1e-11,
            log_images=False, non_orthogonal=skew>0, pressure_non_ortho_steps=3 if skew>0 else 1)
        sim.make_divergence_free()
        g = LESModel(domain, "NONE").geometry
        sim._PISO_split_step(10, torch.tensor([0.02], dtype=DTYPE))
        u = g.velocity()
        res[incremental] = float(g.divergence(g.fluxes(u)).norm()/g.gradient(u).norm())
    LOG.info("relative divergence of the velocity: %s", res)
    check("divergence with incremental pressure, relative to the one without", res[True]/res[False], 0.4)

def test_mean_velocity_force(**kwargs):
    # laminar channel at constant flow rate: the force has to approach 3*nu*Ubar/delta^2
    domain = make_box((4, 32, 4), (1., 2., 1.), viscosity=0.5, walls=True)
    set_velocity(domain, lambda x: [torch.ones_like(x[0]), 0*x[0], 0*x[0]])
    force = MeanVelocityForce(domain, [1., 0, 0])
    les = LESModel(domain, "WALE", force=force)
    sim = PISOtorch_simulation.Simulation(domain=domain, prep_fn={"PRE": les.update}, time_scheme="BDF2", pressure_predictor=True, advection_tol=1e-9, pressure_tol=1e-9, log_images=False)
    sim._PISO_split_step(60, torch.tensor([0.05], dtype=DTYPE))
    check("bulk velocity error", abs(float(force.mean_velocity(domain)[0])-1), 1e-4)
    check("force error", abs(force.force/1.5-1), 1e-2)
    check("wall shear stress error", abs(float(les.wall_shear_stress()[0].mean())/1.5-1), 1e-2)

def get_tests():
    single = {"-": {}}
    return {
        "models": (test_models, single),
        "filter_width": (test_filter_width, single),
        "variable_viscosity": (test_variable_viscosity, {"orthogonal": {"skew": 0., "blocks": 1}, "skewed": {"skew": 1., "blocks": 1}, "skewed_2blocks": {"skew": 1., "blocks": 2}, "skewed_rotated": {"skew": 1., "blocks": "rotated"}}),
        "time_scheme": (test_time_scheme, single),
        "restart": (test_restart, single),
        "incremental_pressure": (test_incremental_pressure, {"orthogonal": {"skew": 0., "blocks": 1}, "skewed_rotated": {"skew": 1., "blocks": "rotated"}}),
        "mean_velocity_force": (test_mean_velocity_force, single),
    }

def get_test_params(setup):
    return setup
