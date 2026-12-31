# testing the RANS turbulence models (lib/turbulence) and the extension features they use:
# viscosity at boundaries, per-cell passive scalar viscosity, upwind/hybrid and non-conservative advection

import itertools, math

from lib.util.logging import setup_run, get_logger, close_logging

import torch
import PISOtorch
import PISOtorch_diff
import PISOtorch_simulation
from lib.turbulence.operators import DomainGeometry
from lib.turbulence.rans import KEpsilon, KOmega, KOmegaSST, LaunderSharmaKE, Wall, Inlet

assert torch.cuda.is_available()
cuda_device = torch.device("cuda")
cpu_device = torch.device("cpu")

LOG = get_logger("test_rans")

DTYPE = torch.float64
DIRICHLET, NEUMANN = PISOtorch.BoundaryConditionType.DIRICHLET, PISOtorch.BoundaryConditionType.NEUMANN
SCHEMES = [PISOtorch.AdvectionScheme.CENTRAL, PISOtorch.AdvectionScheme.HYBRID, PISOtorch.AdvectionScheme.UPWIND]
NON_ORTHO_FLAGS = 25 # as used by PISOtorch_simulation

# ---- setups

def make_grid(res, x0=0.0, size_x=1.0, skew=0.08):
    # res: x,y[,z]
    y, x = torch.meshgrid(torch.linspace(0, 1, res[1]+1, dtype=DTYPE), torch.linspace(0, 1, res[0]+1, dtype=DTYPE), indexing="ij")
    grid = [x0 + size_x*x + skew*torch.sin(2*math.pi*y)*torch.sin(math.pi*x), y + skew*torch.sin(2*math.pi*x)*torch.sin(math.pi*y)]
    if len(res)==3:
        z = torch.linspace(0, 0.8, res[2]+1, dtype=DTYPE)[:,None,None]
        grid = [grid[0][None] + 0.05*torch.sin(3*z), grid[1][None].repeat(res[2]+1,1,1)]
        grid.append(z.expand_as(grid[0]) + 0.05*torch.sin(3*grid[0]))
    return torch.stack(grid)[None].to(cuda_device).contiguous()

def make_domain(dims, viscosity=0.03, channels=2):
    return PISOtorch.Domain(dims, torch.tensor([viscosity], dtype=DTYPE), name="RANStest", dtype=DTYPE, device=cuda_device, passiveScalarChannels=channels)

def randomize(domain, scalar_types):
    rand = lambda *shape: torch.randn(*shape, dtype=DTYPE, device=cuda_device)
    dims, channels = domain.getSpatialDims(), domain.getPassiveScalarChannels()
    for block in domain.getBlocks():
        shape = list(block.pressure.shape[2:])
        block.setVelocity(rand(1, dims, *shape)); block.setPassiveScalar(rand(1, channels, *shape)); block.setPressure(rand(1, 1, *shape))
        for bound_idx, bound in block.getFixedBoundaries():
            bound_shape = list(shape); bound_shape[dims-1-bound_idx//2] = 1
            bound.setVelocity(rand(1, dims, *bound_shape)); bound.setPassiveScalar(rand(1, channels, *bound_shape)); bound.setPassiveScalarType(scalar_types)

def make_one_block(res, scalar_types=[DIRICHLET, NEUMANN], skew=0.08):
    torch.manual_seed(0)
    domain = make_domain(len(res))
    domain.CreateBlock(vertexCoordinates=make_grid(res, skew=skew), name="Block").CloseAllBoundaries()
    randomize(domain, scalar_types); domain.PrepareSolve()
    return domain

def make_two_blocks(res, scalar_types=[DIRICHLET, NEUMANN]):
    # the second block is rotated by 90 degree, i.e. the connection is +x to -y with one inverted axis
    torch.manual_seed(0)
    domain = make_domain(2)
    block1 = domain.CreateBlock(vertexCoordinates=make_grid(res), name="Block1")
    block2 = domain.CreateBlock(vertexCoordinates=torch.flip(make_grid(res, x0=1.0, size_x=0.7).transpose(-1, -2), (-1,)).contiguous(), name="Block2")
    block1.CloseAllBoundaries(); block2.CloseAllBoundaries()
    block1.ConnectBlock("+x", block2, "-y", "+x")
    randomize(domain, scalar_types); domain.PrepareSolve()
    return domain

def set_random_viscosities(domain, seed=1):
    torch.manual_seed(seed)
    rand = lambda *shape: torch.rand(*shape, dtype=DTYPE, device=cuda_device)
    for block in domain.getBlocks():
        block.setViscosity(0.03*(1 + 3*rand(*block.pressure.shape)))
        block.setPassiveScalarViscosity(0.05*(1 + 3*rand(1, 2, *block.pressure.shape[2:])))
        for bound_idx, bound in block.getFixedBoundaries():
            shape = list(block.pressure.shape); shape[-1-bound_idx//2] = 1
            bound.setViscosity(0.1*rand(*shape))
    domain.UpdateDomainData()

# ---- tests

def csr_matmul(matrix, x):
    row = matrix.row.long()
    row = torch.repeat_interleave(torch.arange(row.numel()-1, device=x.device), row[1:]-row[:-1])
    return torch.zeros_like(x).index_add_(0, row, matrix.value*x[matrix.index.long()])

def test_matrix(setup):
    domain_setup_fn = setup
    # compare the (orthogonal part of the) matrix to an independent implementation
    domain = domain_setup_fn()
    set_random_viscosities(domain)
    g, blocks, time_step = DomainGeometry(domain), domain.getBlocks(), 0.05
    cells = torch.arange(g.cells, device=cuda_device)
    inner = ~g.is_ghost
    assert (g.neighbor[g.neighbor[inner], g.neighbor_face[inner]]==cells[:,None].expand_as(g.neighbor)[inner]).all(), "neighbor relation is not symmetric"
    flux = g.fluxes(g.velocity())
    x = torch.randn(g.cells, dtype=DTYPE, device=cuda_device)
    for scheme, non_conservative, channel in itertools.product(SCHEMES, (False, True), (None, 0, 1)):
        for_scalar = channel is not None
        PISOtorch.SetupAdvectionMatrix(domain, torch.tensor([time_step], dtype=DTYPE), 0, forPassiveScalar=for_scalar, passiveScalarChannel=channel or 0,
            advectionScheme=scheme, nonConservative=non_conservative)
        if for_scalar:
            viscosity = g.extend(g.flat([b.passiveScalarViscosity for b in blocks])[:,channel])
            zero_gradient = torch.cat([torch.full_like(b["cells"], blocks[b["block"]].getBoundary(b["face"]).passiveScalarTypes[channel]==NEUMANN, dtype=torch.bool) for b in g.boundaries])
        else:
            viscosity = torch.cat([b.viscosity.reshape(-1) for b in blocks] + [blocks[b["block"]].getBoundary(b["face"]).viscosity.reshape(-1) for b in g.boundaries])
            zero_gradient = torch.zeros(g.ghosts, dtype=torch.bool, device=cuda_device)
        zero_gradient = torch.cat([torch.zeros(g.cells, dtype=torch.bool, device=cuda_device), zero_gradient])[g.neighbor]
        D = g.face_diffusion(viscosity)
        D_scheme = {SCHEMES[0]: D, SCHEMES[1]: torch.maximum(D, flux.abs()/2), SCHEMES[2]: D + flux.abs()/2}[scheme]
        D_wall = 2*torch.repeat_interleave(g._alpha[:g.cells], 2, dim=1)*viscosity[g.neighbor]
        x_n = torch.cat([x, torch.zeros(g.ghosts, dtype=DTYPE, device=cuda_device)])[g.neighbor] # homogeneous boundary values
        x_n = torch.where(zero_gradient, x[:,None], x_n)
        advection = torch.where(g.is_ghost, flux*x_n, flux*0.5*(x[:,None] + x_n))
        diffusion = torch.where(g.is_ghost, D_wall, D_scheme)*(x_n - x[:,None])
        expected = x/time_step + (advection - diffusion).sum(1)/g.det - (flux.sum(1)/g.det*x if non_conservative else 0)
        error = ((csr_matmul(domain.C, x) - expected).abs().max()/expected.abs().max()).item()
        assert error<1e-12, "matrix mismatch %.1e for %s, non-conservative %s, scalar channel %s"%(error, scheme, non_conservative, channel)
    LOG.info("advection matrices match")

def test_gradients(setup):
    domain_setup_fn = setup
    # gradcheck of the assembly with viscosity at boundaries, per-cell scalar viscosity and the advection schemes
    time_step = torch.tensor([0.05], dtype=DTYPE)
    def check(name, tensor_filter, function):
        domain = domain_setup_fn()
        set_random_viscosities(domain)
        PISOtorch.CopyVelocityResultFromBlocks(domain); PISOtorch.CopyScalarResultFromBlocks(domain)
        PISOtorch.SetupAdvectionMatrix(domain, time_step, NON_ORTHO_FLAGS)
        structure, tensors = PISOtorch_diff.flatten_domain(domain, tensor_filter)
        def fn(*inputs):
            inputs = iter(inputs)
            PISOtorch_diff.set_domain_tensors_from_flat(domain, structure, [None if t is None else next(inputs) for t in tensors])
            domain.UpdateDomainData()
            return function(domain)
        torch.autograd.gradcheck(fn, [t.detach().clone().requires_grad_(True) for t in tensors if t is not None], eps=1e-6, atol=1e-5, nondet_tol=1e-7)
        domain.Detach()
        LOG.info("gradcheck %s passed", name)
    for scheme, non_conservative in itertools.product(SCHEMES, (False, True)):
        args = dict(advectionScheme=scheme, nonConservative=non_conservative)
        check("matrix for velocity %s"%(args,), ["VELOCITY", "BOUNDARY_VELOCITY", "VISCOSITY_BLOCK", "BOUNDARY_VISCOSITY"],
            lambda domain: PISOtorch_diff.SetupAdvectionMatrix(domain, time_step, NON_ORTHO_FLAGS, **args))
        for channel in (0, 1):
            check("matrix for scalar %d %s"%(channel, args), ["VELOCITY", "BOUNDARY_VELOCITY", "PASSIVE_SCALAR_VISCOSITY_BLOCK"],
                lambda domain: PISOtorch_diff.SetupAdvectionMatrix(domain, time_step, NON_ORTHO_FLAGS, forPassiveScalar=True, passiveScalarChannel=channel, **args))
    check("scalar RHS", ["PASSIVE_SCALAR", "BOUNDARY_PASSIVE_SCALAR", "BOUNDARY_VELOCITY", "PASSIVE_SCALAR_VISCOSITY_BLOCK", "PASSIVE_SCALAR_RESULT"],
        lambda domain: PISOtorch_diff.SetupAdvectionScalar(domain, time_step, NON_ORTHO_FLAGS))
    check("velocity RHS", ["VELOCITY", "BOUNDARY_VELOCITY", "VISCOSITY_BLOCK", "BOUNDARY_VISCOSITY", "VELOCITY_RESULT"],
        lambda domain: PISOtorch_diff.SetupAdvectionVelocity(domain, time_step, NON_ORTHO_FLAGS))
    def pressure_rhs(domain):
        PISOtorch_diff.SetupPressureRHS(domain, time_step, NON_ORTHO_FLAGS)
        return domain.pressureRHS, domain.pressureRHSdiv
    check("pressure RHS", ["VELOCITY", "BOUNDARY_VELOCITY", "VISCOSITY_BLOCK", "BOUNDARY_VISCOSITY", "VELOCITY_RESULT", "A", "C"], pressure_rhs)

def test_pressure_gradient(setup):
    domain_setup_fn = setup
    # the pressure gradient of the momentum predictor has to be the one of the velocity correction
    domain = domain_setup_fn()
    g = DomainGeometry(domain)
    reference = PISOtorch.ComputePressureGradient(domain, False, 0).reshape(g.dims, -1).T
    gradient = g.gradient(g.extend_linear(g.flat([b.pressure for b in domain.getBlocks()])[:,0]))
    assert torch.allclose(gradient, reference, rtol=1e-10, atol=1e-10)

def test_decay(setup):
    model_fn = setup
    # decay of homogeneous turbulence, analytic solution. 1st order in time
    errors = []
    k0, eps0, t_end = 1.0, 1.0, 2.0
    for steps in (100, 200):
        domain = make_domain(2, viscosity=1e-5, channels=0)
        domain.CreateBlock(vertexCoordinates=make_grid([4, 4], skew=0.0), name="Block").MakeAllPeriodic()
        domain.PrepareSolve()
        model = model_fn(domain, {}, k0, eps0 if model_fn is KEpsilon else eps0/(0.09*k0))
        sim = PISOtorch_simulation.Simulation(domain=domain, prep_fn=model.register(), non_orthogonal=False, **model.simulation_args)
        with torch.no_grad():
            sim._PISO_split_step(steps, torch.tensor([t_end/steps], dtype=DTYPE))
        if model_fn is KEpsilon:
            k = k0*(1 + (model.C2-1)*eps0/k0*t_end)**(-1/(model.C2-1))
        else:
            beta = model.beta if model_fn is KOmega else model.beta[1]
            k = k0*(1 + beta*eps0/(0.09*k0)*t_end)**(-0.09/beta)
        errors.append(abs(model.k.mean().item()/k - 1))
    LOG.info("relative errors of k: %s", errors)
    assert errors[1]<0.02 and 1.8<errors[0]/errors[1]<2.2, "wrong decay: %s"%(errors,)

def test_transport_convergence(setup):
    scheme = setup
    # manufactured steady solution of the transport equation of the models on a curvilinear grid
    errors = []
    for res in (16, 32):
        domain = make_one_block([res, res], skew=0.06)
        model = KOmega(domain, {(0,i): Inlet(k=1.0, omega=1.0) for i in range(4)}, 1.0, 1.0, advection_scheme=scheme)
        g = model.geometry
        pos = torch.cat([g.centers]+[b["center"] for b in g.boundaries]).requires_grad_(True)
        x, y = pos[:,0], pos[:,1]
        u = torch.stack([torch.sin(2*x)*torch.cos(3*y), -2/3*torch.cos(2*x)*torch.sin(3*y)], -1)
        phi, diffusivity, sink = 2 + torch.sin(3*x)*torch.cos(2*y), 0.02*(1 + x**2 + y), 1 + y**2
        grad_phi, = torch.autograd.grad(phi.sum(), pos, create_graph=True)
        diffusion = sum(torch.autograd.grad((diffusivity*grad_phi[:,i]).sum(), pos, retain_graph=True)[0][:,i] for i in range(2))
        source = ((u*grad_phi).sum(1) - diffusion + sink*phi).detach()[:g.cells]
        flux, result, phi = g.fluxes(u.detach()), torch.full([g.cells], 2.0, dtype=DTYPE, device=cuda_device), phi.detach()
        for _ in range(300):
            last, result = result, model._transport(result, phi[g.cells:], diffusivity.detach(), source, sink.detach()[:g.cells], 1.6/res, flux)
            if (last-result).abs().max()<1e-9: break
        errors.append((((result-phi[:g.cells])**2*g.det).sum()/g.det.sum()).sqrt().item())
    order = math.log2(errors[0]/errors[1])
    LOG.info("%s: errors %s, order %.2f", scheme, errors, order)
    assert order > (0.85 if scheme=="upwind" else 1.85), "wrong convergence order %.2f"%(order,)

def test_differentiable(setup):
    model_fn = setup
    # gradient of 3 RANS steps in a lid-driven cavity w.r.t. a model coefficient and the initial velocity, compared to finite differences
    name, value = {KEpsilon: ("C1", 1.44), LaunderSharmaKE: ("C1", 1.44), KOmega: ("gamma", 0.52), KOmegaSST: ("a1", 0.31)}[model_fn]
    def loss_fn(coefficient, velocity, differentiable):
        domain = make_domain(2, viscosity=1e-3, channels=0)
        block = domain.CreateBlock(vertexCoordinates=make_grid([8, 7], skew=0.05), name="Block")
        block.CloseAllBoundaries()
        block.getBoundary("+y").setVelocity(torch.tensor([[1.0, 0.0]], dtype=DTYPE, device=cuda_device))
        block.setVelocity(velocity)
        domain.PrepareSolve()
        walls = {(0,i): Wall("resolved" if model_fn is LaunderSharmaKE else "wall_function") for i in range(4)}
        model = model_fn(domain, walls, 0.01, 0.01 if issubclass(model_fn, KEpsilon) else 5.0, tol=1e-13, **{name: coefficient})
        sim = PISOtorch_simulation.Simulation(domain=domain, prep_fn=model.register(), pressure_tol=1e-13, advection_tol=1e-13, pressure_use_BiCG=True,
            pressure_diagonal_scaling=True, differentiable=differentiable, **model.simulation_args)
        with torch.enable_grad() if differentiable else torch.no_grad():
            assert sim._PISO_split_step(3, torch.tensor([0.02], dtype=DTYPE))
        u = domain.getBlock(0).velocity
        weight = torch.sin(torch.arange(u.numel(), device=cuda_device, dtype=DTYPE)).reshape(u.shape)
        return (u*weight).sum() + 10*(model.k*weight[0,0].reshape(-1)).sum() + 10*model.nut.sum()
    torch.manual_seed(4)
    coefficient = torch.tensor(value, dtype=DTYPE, device=cuda_device, requires_grad=True)
    velocity = (0.1*torch.randn(1, 2, 7, 8, dtype=DTYPE, device=cuda_device)).requires_grad_(True)
    grads = torch.autograd.grad(loss_fn(coefficient, velocity, True), (coefficient, velocity))
    direction = torch.randn_like(velocity); direction /= direction.norm()
    coefficient, velocity, eps = coefficient.detach(), velocity.detach(), 1e-5
    for grad, d_coefficient, d_velocity in ((grads[0], eps, 0), ((grads[1]*direction).sum(), 0, eps*direction)):
        reference = (loss_fn(coefficient+d_coefficient, velocity+d_velocity, False) - loss_fn(coefficient-d_coefficient, velocity-d_velocity, False)).item()/(2*eps)
        LOG.info("gradient %.8e, finite difference %.8e", grad.item(), reference)
        assert abs(grad.item()-reference) < 1e-4*max(abs(reference), 1e-3), "gradient %.8e does not match finite difference %.8e"%(grad.item(), reference)

def test_extruded(setup):
    # a 3D simulation on an extruded grid has to give the 2D result
    model_fn = setup
    results = []
    for dims in (2, 3):
        domain = make_domain(dims, viscosity=1e-4, channels=0)
        grid = make_grid([8, 7], skew=0.05)
        if dims==3:
            z = torch.linspace(0, 0.5, 5, dtype=DTYPE, device=cuda_device)[None,None,:,None,None].expand(1, 1, 5, 8, 9)
            grid = torch.cat([grid[:,:,None].expand(1, 2, 5, 8, 9), z], 1).contiguous()
        block = domain.CreateBlock(vertexCoordinates=grid, name="Block")
        block.CloseAllBoundaries()
        if dims==3: block.MakePeriodic("z")
        block.getBoundary("+y").setVelocity(torch.tensor([[1.0]+[0.0]*(dims-1)], dtype=DTYPE, device=cuda_device))
        domain.PrepareSolve()
        model = model_fn(domain, {(0,i): Wall() for i in range(4)}, 0.01, 0.01 if model_fn is KEpsilon else 5.0, tol=1e-12)
        sim = PISOtorch_simulation.Simulation(domain=domain, prep_fn=model.register(), pressure_tol=1e-12, advection_tol=1e-12, pressure_use_BiCG=True,
            pressure_diagonal_scaling=True, **model.simulation_args)
        with torch.no_grad():
            assert sim._PISO_split_step(10, torch.tensor([0.02], dtype=DTYPE))
        results.append([block.velocity[:,:2], *(f[0] for f in model.fields().values())])
    for t2, t3 in zip(*results):
        error = ((t3 - t2[:,:,None]).abs().max()/t2.abs().max()).item()
        assert error<1e-7, "3D result differs from 2D by %.1e"%(error,)

def get_tests():
    # the setup functions are passed to the tests, which are domains or the models and schemes to be tested
    grids = {
        "2D": lambda: make_one_block([7, 6]),
        "2D-rotatedConnection": lambda: make_two_blocks([5, 6]),
        "3D": lambda: make_one_block([5, 4, 3]),
    }
    small_grids = {
        "2D": lambda: make_one_block([4, 3]),
        "2D-rotatedConnection": lambda: make_two_blocks([3, 3]),
        "3D": lambda: make_one_block([3, 3, 3]),
    }
    return {
        "matrix": (test_matrix, grids),
        "pressure_gradient": (test_pressure_gradient, grids),
        "gradients": (test_gradients, small_grids),
        "decay": (test_decay, {"k-epsilon": KEpsilon, "k-omega": KOmega, "k-omega-SST": KOmegaSST}),
        "transport_convergence": (test_transport_convergence, {scheme: scheme for scheme in ("upwind", "limitedLinear", "linearUpwind", "linear")}),
        "extruded": (test_extruded, {"k-epsilon": KEpsilon, "k-omega-SST": KOmegaSST}),
        "differentiable": (test_differentiable, {"k-epsilon": KEpsilon, "k-omega": KOmega, "k-omega-SST": KOmegaSST, "Launder-Sharma": LaunderSharmaKE}),
    }

def get_test_params(setup):
    return {"setup": setup}
