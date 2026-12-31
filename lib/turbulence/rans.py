"""
Two-equation RANS turbulence models for PISOtorch: standard k-epsilon, k-omega (Wilcox), k-omega SST (Menter) and low-Reynolds-number k-epsilon (Launder-Sharma).

The models follow the definitions (coefficients, limiters, wall functions, solution order) of the OpenFOAM models kEpsilon, kOmega, kOmegaSST and LaunderSharmaKE.
The turbulence equations are solved segregated and implicitly after every PISO step, the eddy viscosity then acts on the next one:
- time: implicit Euler, sinks are implicit and production is explicit, which keeps the variables positive
- advection: implicit upwind with explicit correction to a higher order scheme (TVD limitedLinear by default), in the non-conservative form u*grad(x)
- diffusion: implicit, the non-orthogonal parts are explicit
All operations are tracked by autograd when the simulation is differentiable.
Known issue: gradients through complete time steps do not match finite differences yet, see test_differentiable in tests/rans.py.

Usage:
    model = KOmegaSST(domain, {(0,"-x"): Inlet(k=k_in, omega=omega_in), (0,"+x"): Outlet(), (0,"-y"): Wall(), (0,"+y"): Symmetry()}, k=k_in, omega=omega_in)
    sim = Simulation(domain, prep_fn=model.register(prep_fn), **model.simulation_args, ...)
"""

import math
import torch
import PISOtorch
import PISOtorch_diff
from PISOtorch_simulation import append_prep_fn, prepend_prep_fn
from .operators import DomainGeometry

KAPPA, E_WALL, CMU = 0.41, 9.8, 0.09


# ---- boundary conditions for the turbulence variables

class Wall:
    """
    treatment: 'wall_function' for walls with the first cell in the log layer (y+>30), with a zero gradient of k. There is no wall viscosity below y+=11.5.
               'resolved' for y+<~1: k=0 at the wall and no wall viscosity.
    blending: of the viscous and log layer values of omega: 'stepwise' (switch at y+=11.5) or 'binomial' (sqrt(vis^2+log^2))
    low_re_correction: use the viscous value of epsilon and no production in the cells with y+<11.5. Otherwise the log layer values are used for all y+, which is the default of OpenFOAM.
    """
    def __init__(self, treatment="wall_function", blending="stepwise", low_re_correction=False):
        assert treatment in ("wall_function", "resolved") and blending in ("stepwise", "binomial")
        self.treatment, self.blending, self.low_re_correction = treatment, blending, low_re_correction

class Inlet:
    """prescribed k and epsilon or omega, each a float or a tensor that matches the boundary (NCDHW with C=1)"""
    def __init__(self, k, epsilon=None, omega=None):
        self.k, self.epsilon, self.omega = k, epsilon, omega

class Outlet:
    """zero gradient, no viscous stress"""

class Symmetry:
    """zero gradient, no viscous stress and no flux. Also sets the velocity of the boundary"""

FACES = {"-x": 0, "+x": 1, "-y": 2, "+y": 3, "-z": 4, "+z": 5}

def inlet_turbulence(velocity, intensity, length, Cmu=CMU):
    """k, epsilon and omega from the turbulence intensity (e.g. 0.05) and the mixing length"""
    k = 1.5*(velocity*intensity)**2
    return k, Cmu**0.75*k**1.5/length, k**0.5/(Cmu**0.25*length)

def _y_plus_laminar():
    y = 11.
    for _ in range(20): y = math.log(max(E_WALL*y, 1.))/KAPPA
    return y
YPLUS_LAM = _y_plus_laminar()


class RANSModel:
    """
    Base class, see the module documentation.
    domain: has to be prepared for solving. The molecular viscosity is that of the domain, viscosities of the blocks are overwritten with the effective one.
    boundaries: dict {(block index, face): Wall/Inlet/Outlet/Symmetry} for all fixed boundaries of the domain. face is the index or name (e.g. '-x')
    k, epsilon/omega: initial values, float or list of tensors (one N1DHW tensor per block)
    forcing: optional list of velocity sources, one for each block (NC or NCDHW). Do not set sources on the blocks directly, they are overwritten.
    advection_scheme: for the turbulence variables: 'upwind', 'limitedLinear', 'linearUpwind' or 'linear'
    velocity_advection_scheme: for the momentum equation: 'central' as in the solver, or implicit 'upwind' with explicit correction to 'limitedLinear', 'linearUpwind', 'LUST' or 'linear'
    pressure_predictor: include the gradient of the last pressure in the momentum predictor. Without it there is a splitting error that grows with viscosity*time_step/cell_size^2.
    prandtl, turbulent_prandtl: floats or lists with one value for each passive scalar channel of the domain. Sets the diffusivity of the passive scalars if given.
    """
    second_name = None # 'epsilon' or 'omega'

    def __init__(self, domain, boundaries, k, second, forcing=None, advection_scheme="limitedLinear", velocity_advection_scheme="linearUpwind", pressure_predictor=True,
                 prandtl=None, turbulent_prandtl=0.85, tol=1e-9, max_iter=2000, nut_max_ratio=1e5, k_min=1e-15, second_min=1e-15, dtype=torch.float64):
        self.domain, self.dtype = domain, dtype
        self.geometry = g = DomainGeometry(domain, dtype)
        self.forcing, self.advection_scheme, self.velocity_advection_scheme = forcing, advection_scheme, velocity_advection_scheme
        self.pressure_predictor, self.prandtl, self.turbulent_prandtl = pressure_predictor, prandtl, turbulent_prandtl
        self.tol, self.max_iter, self.nut_max_ratio, self.k_min, self.second_min = tol, max_iter, nut_max_ratio, k_min, second_min
        self.frozen = False # set True to keep the eddy viscosity constant

        self._load_viscosity()
        boundaries = {(b, FACES.get(f, f)): v for (b, f), v in boundaries.items()}
        missing = [(b["block"], b["face"]) for b in g.boundaries if (b["block"], b["face"]) not in boundaries]
        if missing: raise ValueError("No turbulence boundary condition for the fixed boundaries (block, face) %s"%(missing,))
        for b in g.boundaries: b["bc"] = boundaries[(b["block"], b["face"])]
        self.walls = [b for b in g.boundaries if isinstance(b["bc"], Wall)]
        self._setup_walls()
        self._setup_matrix()

        self.k, self.second = self._init_field(k), self._init_field(second)
        self._setup_boundary_values()
        self.time_scale = None
        u = g.velocity()
        self.nut = self._limit_nut(self._compute_nut(self.k, self.second, g.gradient(u)))

    # ---- setup

    def _load_viscosity(self):
        """molecular viscosity on the device, updated from the domain at the start of every step"""
        v = self.domain.viscosity
        self._nu_max = self.nut_max_ratio*float(v) if self.nut_max_ratio else None
        self.nu = v.to(self.geometry.device, self.dtype).reshape(-1)[0]

    def _init_field(self, v):
        g = self.geometry
        if isinstance(v, (float, int)): return torch.full([g.cells], float(v), dtype=self.dtype, device=g.device)
        return (v if v.dim()==1 else g.flat([v])).reshape(-1).to(g.device, self.dtype) if isinstance(v, torch.Tensor) else g.flat(v).reshape(-1).to(self.dtype)

    def _setup_walls(self):
        g = self.geometry
        faces = lambda key, dt: torch.cat([torch.empty(0, dtype=dt, device=g.device)]+[key(b) for b in self.walls])
        self.wall_cells = faces(lambda b: b["cells"], torch.long)
        self.wall_ghosts = faces(lambda b: torch.arange(b["slice"].start, b["slice"].stop, device=g.device), torch.long)
        self.wall_y = faces(lambda b: g.wall_normal_distance(b), self.dtype)
        self.wall_functions = faces(lambda b: torch.full_like(b["cells"], b["bc"].treatment=="wall_function", dtype=torch.bool), torch.bool)
        self.wall_low_re = faces(lambda b: torch.full_like(b["cells"], b["bc"].low_re_correction, dtype=torch.bool), torch.bool)
        self.wall_binomial = faces(lambda b: torch.full_like(b["cells"], b["bc"].blending=="binomial", dtype=torch.bool), torch.bool)
        count = torch.zeros(g.cells, dtype=self.dtype, device=g.device).index_add_(0, self.wall_cells, torch.ones_like(self.wall_y))
        self.wall_weight = 1/count[self.wall_cells] # for cells with multiple walls
        self.is_wall_cell = count>0
        self.has_wall_functions = bool(self.wall_functions.any())
        self.is_wall_function_cell = self._wall_average(self.wall_functions.to(self.dtype))>0
        self.wall_distance = g.wall_distance(self.walls) if self.walls else torch.full([g.cells], 1e10, dtype=self.dtype, device=g.device)

    def _wall_average(self, face_values):
        """values of the wall faces to the wall cells, [cells]"""
        return torch.zeros(self.geometry.cells, dtype=self.dtype, device=self.geometry.device).index_add(0, self.wall_cells, face_values*self.wall_weight)

    def _setup_matrix(self):
        """structure of the matrix, sorted by row and column"""
        g = self.geometry
        rows = torch.arange(g.cells, device=g.device)
        self._inner = ~g.is_ghost
        r = torch.cat([rows, rows[:, None].expand_as(g.neighbor)[self._inner]])
        c = torch.cat([rows, g.neighbor[self._inner]])
        self._order = torch.argsort(r*g.cells + c)
        self._matrix_col = c
        self._matrix_row = r
        self._csr_index = c[self._order].to(torch.int32)
        self._csr_row = torch.cat([torch.zeros(1, dtype=torch.long, device=g.device), torch.cumsum(torch.bincount(r, minlength=g.cells), 0)]).to(torch.int32)

    def _setup_boundary_values(self):
        """values of the variables at the boundary faces [ghosts], nan for zero gradient"""
        g = self.geometry
        nan = torch.full([g.ghosts], math.nan, dtype=self.dtype, device=g.device)
        k, s = nan.clone(), nan.clone()
        for b in g.boundaries:
            bc = b["bc"]
            if isinstance(bc, Inlet):
                val = getattr(bc, self.second_name)
                if val is None: raise ValueError("The inlet needs a value for %s"%(self.second_name,))
                as_tensor = lambda v: v.to(g.device, self.dtype).reshape(-1) if isinstance(v, torch.Tensor) else torch.tensor([float(v)], dtype=self.dtype, device=g.device)
                k[b["slice"]], s[b["slice"]] = as_tensor(bc.k), as_tensor(val)
            elif isinstance(bc, Wall) and bc.treatment=="resolved":
                k[b["slice"]] = 0
        self.k_boundary, self.second_boundary = k, s
        self._resolved_wall_boundary_values()
        self.is_wall = torch.zeros(g.ghosts, dtype=torch.bool, device=g.device); self.is_wall[self.wall_ghosts] = True
        self.is_inlet = torch.zeros_like(self.is_wall)
        for b in g.boundaries: self.is_inlet[b["slice"]] = isinstance(b["bc"], Inlet)
        self.has_inlet = bool(self.is_inlet.any())

    def _resolved_wall_boundary_values(self): pass

    # ---- model definition, implemented by the models

    def _compute_nut(self, k, second, grad_u): raise NotImplementedError
    def _update(self, dt, flux, grad_u): raise NotImplementedError

    # ---- transport equations

    def _limit_nut(self, nut):
        return torch.clamp(nut, max=self._nu_max) if self._nu_max else nut

    def _bound(self, x, minimum):
        """replace negative values by the average of the positive neighbors"""
        if (x>=minimum).all(): return x
        g = self.geometry
        n = torch.where(g.is_ghost, x[:, None].expand_as(g.neighbor), x[torch.where(g.is_ghost, torch.zeros_like(g.neighbor), g.neighbor)])
        return torch.maximum(x, torch.where(x>0, torch.full_like(x, minimum), torch.clamp(n, min=minimum).mean(1)))

    def _nut_boundary(self, nut):
        """eddy viscosity at the boundary faces: wall functions at walls, from the prescribed values at inlets, value of the cell otherwise"""
        g = self.geometry
        zero = torch.zeros(g.ghosts, dtype=self.dtype, device=g.device)
        inlet = zero
        if self.has_inlet:
            f = self.is_inlet
            inlet = zero.index_put((torch.nonzero(f)[:, 0],), self._inlet_nut(self.k_boundary[f], self.second_boundary[f]))
        wall = zero.index_put((self.wall_ghosts,), self.wall_nut())
        cell = torch.cat([nut[b["cells"]] for b in g.boundaries]) if g.boundaries else zero
        return torch.where(self.is_wall, wall, torch.where(self.is_inlet, inlet, cell))

    def _transport(self, x, boundary_values, diffusivity, production, sink, dt, flux, fixed=None, fixed_values=None, minimum=0.):
        """
        solve dx/dt + u*grad(x) = div(diffusivity*grad(x)) + production - sink*x, with production, sink >= 0
        diffusivity: [cells + ghosts], boundary_values: [ghosts], nan for zero gradient. x is set to fixed_values where fixed is True
        """
        g = self.geometry
        xg = g.extend(x, boundary_values)
        prescribed = torch.cat([torch.zeros(g.cells, dtype=torch.bool, device=g.device), ~torch.isnan(boundary_values)])[g.neighbor] # only faces at fixed boundaries

        D = g.face_diffusion(diffusivity)
        off = torch.clamp(flux, max=0) - D # upwind and diffusion
        off = torch.where(g.is_ghost & ~prescribed, torch.zeros_like(off), off)
        diag = -off.sum(1)/g.det + 1/dt + sink
        # explicit parts
        grad = g.gradient(xg)
        rhs = x/dt + production + g.non_orthogonal_laplace(diffusivity, xg, prescribed)
        if self.advection_scheme!="upwind": rhs = rhs + g.deferred_advection(flux, xg, grad, self.advection_scheme)
        rhs = rhs - (torch.where(prescribed, off*xg[g.neighbor], torch.zeros_like(off))).sum(1)/g.det
        off = off/g.det[:, None]

        if fixed is not None:
            off = torch.where(fixed[:, None], torch.zeros_like(off), off)
            diag = torch.where(fixed, torch.ones_like(diag), diag)
            rhs = torch.where(fixed, fixed_values, rhs)
        result = self._solve(diag, off, rhs, x.detach())
        return self._bound(result, minimum)

    def _solve(self, diag, off, rhs, guess):
        """solve for the relative change to the (positive) guess, with rows normalized by diagonal and guess, so the tolerance is relative in every cell"""
        g = self.geometry
        s = torch.clamp(guess, min=1e-30)
        norm = 1/(diag*s)
        off_inner = off[self._inner]
        values = torch.cat([torch.ones_like(diag), off_inner*s[self._matrix_col[g.cells:]]*norm[self._matrix_row[g.cells:]]])
        b = rhs*norm - torch.zeros_like(rhs).index_add(0, self._matrix_row, values)
        A = PISOtorch.CSRmatrix(values[self._order].contiguous(), self._csr_index, self._csr_row)
        change = PISOtorch_diff.linear_solve_GPU(A, b.contiguous(), use_BiCG=True, tol=self.tol, max_iter=self.max_iter, BiCG_with_preconditioner=False)
        return s*(1 + change)

    def step(self, dt):
        """advance the turbulence variables with the current velocity and update the eddy viscosity"""
        if self.frozen: return
        self._load_viscosity()
        g = self.geometry
        u = g.velocity()
        grad_u = g.gradient(u)
        self.k, self.second = self._update(dt, g.fluxes(u), grad_u)
        self.nut = self._limit_nut(self._compute_nut(self.k, self.second, grad_u))

    @staticmethod
    def _production_by_nu(grad_u):
        """grad(u) : dev(grad(u) + grad(u)^T)"""
        return (grad_u*(grad_u + grad_u.transpose(1, 2))).sum((1, 2)) - 2/3*torch.diagonal(grad_u, dim1=1, dim2=2).sum(1)**2

    @staticmethod
    def _strain2(grad_u):
        """2 |symm(grad(u))|^2"""
        return 0.5*((grad_u + grad_u.transpose(1, 2))**2).sum((1, 2))

    # ---- walls

    def wall_y_plus(self, k=None):
        """y+ based on k for the cells at the wall faces"""
        k = self.k if k is None else k
        return CMU**0.25*torch.sqrt(torch.clamp(k[self.wall_cells], min=self.k_min))*self.wall_y/self.nu

    def wall_nut(self):
        """eddy viscosity at the wall faces such that viscosity * (u_cell - u_wall)/y is the wall shear stress of the log law"""
        yp = self.wall_y_plus()
        log = self.wall_functions & (yp>YPLUS_LAM)
        safe = torch.where(log, yp, torch.full_like(yp, 2*YPLUS_LAM))
        return torch.where(log, self.nu*(safe*KAPPA/torch.log(E_WALL*safe) - 1), torch.zeros_like(yp))

    def _wall_production(self, magnitude_grad_u, active):
        """production of k in the cells at the wall faces from the log law where active, 0 otherwise"""
        G = (self.wall_nut() + self.nu)*magnitude_grad_u*CMU**0.25*torch.sqrt(torch.clamp(self.k[self.wall_cells], min=self.k_min))/(KAPPA*self.wall_y)
        return torch.where(self.wall_functions & active, G, torch.zeros_like(G))

    def _wall_velocity_gradient(self):
        g = self.geometry
        u = g.velocity()
        return (u[self.wall_cells] - u[g.cells + self.wall_ghosts])/self.wall_y[:, None]

    def wall_shear_stress(self):
        """list of dicts, one for each wall: block, face, center, y_plus and the kinematic wall shear stress [faces, dims] acting on the wall"""
        g = self.geometry
        n = torch.cat([b["normal"] for b in self.walls])
        du = self._wall_velocity_gradient()
        tau = (self.wall_nut() + self.nu)[:, None]*(du - (du*n).sum(-1, keepdim=True)*n)
        yp, res, i = tau.norm(dim=-1).sqrt()*self.wall_y/self.nu, [], 0
        for b in self.walls:
            s = slice(i, i+b["cells"].numel()); i = s.stop
            res.append({"block": b["block"], "face": b["face"], "center": b["center"], "y_plus": yp[s], "stress": tau[s]})
        return res

    # ---- coupling to the PISO solver

    def update_momentum(self, domain=None, **kwargs):
        """set the effective viscosity and the explicit stress terms on the domain, called before every PISO step"""
        g, domain, dt = self.geometry, self.domain, self.domain.getDtype()
        self._load_viscosity()
        blocks = domain.getBlocks()
        for b in g.boundaries:
            if isinstance(b["bc"], Symmetry): # velocity without its normal component
                uc = blocks[b["block"]].velocity
                axis = g.dims+1-b["face"]//2
                uc = uc.narrow(axis, 0 if b["face"]%2==0 else uc.size(axis)-1, 1)
                n = torch.movedim(b["normal"].reshape(b["shape"]+[g.dims]), -1, 0)[None].to(dt)
                blocks[b["block"]].getBoundary(b["face"]).setVelocity((uc - (uc*n).sum(1, keepdim=True)*n).contiguous())

        nut_b = self._nut_boundary(self.nut)
        nu_eff = torch.cat([self.nut, nut_b]) + self.nu
        for block, v in zip(blocks, g.split(nu_eff[:g.cells], dt)): block.setViscosity(v)
        no_stress = torch.zeros(g.ghosts, dtype=torch.bool, device=g.device)
        for b in g.boundaries:
            if isinstance(b["bc"], (Outlet, Symmetry)): no_stress[b["slice"]] = True
        face_viscosity = torch.where(no_stress, torch.zeros_like(nut_b), nu_eff[g.cells:])
        for b in g.boundaries: blocks[b["block"]].getBoundary(b["face"]).setViscosity(g.split_boundary(b, face_viscosity, dt))

        u = g.velocity()
        grad_u = g.gradient(u)
        source = g.transpose_stress(nu_eff, grad_u, wall_mask=self.is_wall)
        if self.velocity_advection_scheme not in ("central", "upwind"):
            source = source + g.deferred_advection(g.fluxes(u), u, grad_u, self.velocity_advection_scheme)
        if self.forcing is not None:
            source = source + torch.cat([(f.reshape(1, -1).expand(n, g.dims) if f.dim()==2 else g.flat([f])).to(g.device, self.dtype) for f, n in zip(self.forcing, g.sizes)])
        for block, s in zip(blocks, g.split(source, dt)): block.setVelocitySource(s)

        if self.prandtl is not None and domain.hasPassiveScalar():
            C = domain.getPassiveScalarChannels()
            as_list = lambda p: torch.tensor(p if isinstance(p, (list, tuple)) else [p]*C, dtype=self.dtype, device=g.device)
            for block, v in zip(blocks, g.split(self.nu/as_list(self.prandtl) + self.nut[:, None]/as_list(self.turbulent_prandtl), dt)): block.setPassiveScalarViscosity(v)
        domain.UpdateDomainData()

    def _add_pressure_gradient(self, domain=None, **kwargs):
        g = self.geometry
        p = g.flat([b.pressure for b in domain.getBlocks()])[:, 0].to(self.dtype)
        grad = g.gradient(g.extend_linear(p))
        domain.setVelocityRHS(domain.velocityRHS - grad.T.reshape(-1).to(domain.velocityRHS.dtype))
        domain.UpdateDomainData()

    def register(self, prep_fn=None):
        """add the model to the hooks of the simulation, returns the dict"""
        prep_fn = {} if prep_fn is None else prep_fn
        append_prep_fn(prep_fn, "PRE", self.update_momentum) # after changes of the boundaries
        if self.pressure_predictor: append_prep_fn(prep_fn, "POST_VELOCITY_SETUP", self._add_pressure_gradient)
        prepend_prep_fn(prep_fn, "POST", lambda time_step, **kwargs: self.step(float(time_step)))
        return prep_fn

    @property
    def simulation_args(self):
        """settings for PISOtorch_simulation.Simulation that belong to the model"""
        S = PISOtorch.AdvectionScheme
        return {"velocity_advection_scheme": S.CENTRAL if self.velocity_advection_scheme=="central" else S.UPWIND}

    # ---- output

    def fields(self):
        """k, epsilon or omega, and the eddy viscosity as lists of N1DHW tensors, one for each block"""
        g = self.geometry
        return {"k": g.split(self.k), self.second_name: g.split(self.second), "nut": g.split(self.nut)}

    def state_dict(self):
        return {"k": self.k.detach().cpu(), self.second_name: self.second.detach().cpu(), "nut": self.nut.detach().cpu()}

    def load_state_dict(self, state):
        g = self.geometry
        self.k, self.second, self.nut = (state[n].to(g.device, self.dtype) for n in ("k", self.second_name, "nut"))

    def detach(self):
        self.k, self.second, self.nut = self.k.detach(), self.second.detach(), self.nut.detach()


class KEpsilon(RANSModel):
    """standard k-epsilon (Launder and Spalding 1974) with wall functions"""
    second_name = "epsilon"

    def __init__(self, domain, boundaries, k, epsilon, Cmu=0.09, C1=1.44, C2=1.92, sigma_k=1.0, sigma_epsilon=1.3, **kwargs):
        self.Cmu, self.C1, self.C2, self.sigma_k, self.sigma_epsilon = Cmu, C1, C2, sigma_k, sigma_epsilon
        super().__init__(domain, boundaries, k, epsilon, **kwargs)

    def _compute_nut(self, k, epsilon, grad_u): return self.Cmu*k**2/torch.clamp(epsilon, min=self.second_min)
    def _inlet_nut(self, k, epsilon): return self.Cmu*k**2/epsilon

    def _wall_epsilon(self, log):
        k = torch.clamp(self.k[self.wall_cells], min=self.k_min)
        return torch.where(log, CMU**0.75*k**1.5/(KAPPA*self.wall_y), 2*k*self.nu/self.wall_y**2)

    def _update(self, dt, flux, grad_u):
        k, eps, nut = self.k, self.second, self.nut
        nut_all = torch.cat([nut, self._nut_boundary(nut)])
        S = self._production_by_nu(grad_u)
        log = ~self.wall_low_re | (self.wall_y_plus()>YPLUS_LAM)
        G = torch.where(self.is_wall_cell, self._wall_average(self._wall_production(self._wall_velocity_gradient().norm(dim=-1), log)), nut*S)
        eps = self._transport(eps, self.second_boundary, self.nu + nut_all/self.sigma_epsilon, self.C1*self.Cmu*k*S, self.C2*eps/k, dt, flux,
                              self.is_wall_cell, self._wall_average(self._wall_epsilon(log)), self.second_min)
        k = self._transport(k, self.k_boundary, self.nu + nut_all/self.sigma_k, G, eps/k, dt, flux, minimum=self.k_min)
        return k, eps


class LaunderSharmaKE(KEpsilon):
    """low-Reynolds-number k-epsilon (Launder and Sharma 1974) for resolved walls (y+<~1). epsilon is the isotropic part that vanishes at the wall"""

    def __init__(self, domain, boundaries, k, epsilon, **kwargs):
        if any(isinstance(b, Wall) and b.treatment!="resolved" for b in boundaries.values()): raise ValueError("LaunderSharmaKE needs resolved walls")
        super().__init__(domain, boundaries, k, epsilon, **kwargs)

    def _resolved_wall_boundary_values(self): self.second_boundary[self.wall_ghosts] = 0
    def _turbulent_reynolds(self, k, eps): return k**2/(self.nu*torch.clamp(eps, min=self.second_min))
    def _compute_nut(self, k, eps, grad_u):
        return self.Cmu*torch.exp(-3.4/(1 + self._turbulent_reynolds(k, eps)/50)**2)*k**2/torch.clamp(eps, min=self.second_min)
    def _inlet_nut(self, k, eps): return self._compute_nut(k, eps, None)

    def _update(self, dt, flux, grad_u):
        g = self.geometry
        k, eps, nut = self.k, self.second, self.nut
        nut_all = torch.cat([nut, self._nut_boundary(nut)])
        G = nut*self._production_by_nu(grad_u)
        E = 2*self.nu*nut*(g.gradient(g.extend_gradient(grad_u))**2).sum((1, 2, 3))
        # the boundary value of sqrt(k) follows from that of k
        D = 2*self.nu*(g.gradient(torch.sqrt(torch.clamp(g.extend(k, self.k_boundary), min=0) + 1e-30))**2).sum(1)
        f2 = 1 - 0.3*torch.exp(-torch.clamp(self._turbulent_reynolds(k, eps)**2, max=50))
        eps = self._transport(eps, self.second_boundary, self.nu + nut_all/self.sigma_epsilon, self.C1*G*eps/k + E, self.C2*f2*eps/k, dt, flux, minimum=self.second_min)
        k = self._transport(k, self.k_boundary, self.nu + nut_all/self.sigma_k, G, (eps + D)/k, dt, flux, minimum=self.k_min)
        return k, eps


class KOmega(RANSModel):
    """k-omega (Wilcox), with the coefficients of OpenFOAM"""
    second_name = "omega"
    beta_wall = 0.075

    def __init__(self, domain, boundaries, k, omega, beta_star=0.09, beta=0.072, gamma=0.52, alpha_k=0.5, alpha_omega=0.5, **kwargs):
        self.beta_star, self.beta, self.gamma, self.alpha_k, self.alpha_omega = beta_star, beta, gamma, alpha_k, alpha_omega
        super().__init__(domain, boundaries, k, omega, **kwargs)

    def _compute_nut(self, k, omega, grad_u): return k/torch.clamp(omega, min=self.second_min)
    def _inlet_nut(self, k, omega): return k/omega

    def _wall_omega(self):
        """viscous sublayer value 6 nu/(beta y^2) or log layer value sqrt(k)/(Cmu^0.25 kappa y) in the cells at the wall faces"""
        vis = 6*self.nu/(self.beta_wall*self.wall_y**2)
        log = torch.sqrt(torch.clamp(self.k[self.wall_cells], min=self.k_min))/(CMU**0.25*KAPPA*self.wall_y)
        step = torch.where(self.wall_y_plus()>YPLUS_LAM, log, vis)
        return torch.where(self.wall_functions, torch.where(self.wall_binomial, torch.sqrt(vis**2 + log**2), step), vis)

    def _update(self, dt, flux, grad_u):
        k, omega, nut = self.k, self.second, self.nut
        nut_all = torch.cat([nut, self._nut_boundary(nut)])
        S = self._production_by_nu(grad_u)
        G = self._production(nut*S)
        omega = self._transport(omega, self.second_boundary, self.nu + self.alpha_omega*nut_all, self.gamma*S, self.beta*omega, dt, flux,
                                self.is_wall_cell, self._wall_average(self._wall_omega()), self.second_min)
        k = self._transport(k, self.k_boundary, self.nu + self.alpha_k*nut_all, G, self.beta_star*omega, dt, flux, minimum=self.k_min)
        return k, omega

    def _production(self, G):
        """replaces the production in cells at walls with wall functions"""
        if not self.has_wall_functions: return G
        return torch.where(self.is_wall_function_cell, self._wall_average(self._wall_production(self._wall_velocity_gradient().norm(dim=-1), self.wall_y_plus()>YPLUS_LAM)), G)


class KOmegaSST(KOmega):
    """k-omega SST (Menter, Kuntz and Langtry 2003)"""

    def __init__(self, domain, boundaries, k, omega, a1=0.31, b1=1.0, c1=10.0, beta_star=0.09, alpha_k=(0.85, 1.0), alpha_omega=(0.5, 0.856), beta=(0.075, 0.0828), gamma=(5/9, 0.44), **kwargs):
        self.a1, self.b1, self.c1 = a1, b1, c1
        super().__init__(domain, boundaries, k, omega, beta_star=beta_star, beta=beta, gamma=gamma, alpha_k=alpha_k, alpha_omega=alpha_omega, **kwargs)

    def _F2(self, k, omega):
        y = self.wall_distance
        a = torch.clamp(torch.maximum(2*torch.sqrt(k)/(self.beta_star*omega*y), 500*self.nu/(y**2*omega)), max=100)
        return torch.tanh(a**2)

    def _F1(self, k, omega, CD):
        y = self.wall_distance
        a = torch.maximum(torch.sqrt(k)/(self.beta_star*omega*y), 500*self.nu/(y**2*omega))
        a = torch.minimum(a, 4*self.alpha_omega[1]*k/(torch.clamp(CD, min=1e-10)*y**2))
        return torch.tanh(torch.clamp(a, max=10)**4)

    def _compute_nut(self, k, omega, grad_u):
        S = torch.sqrt(self._strain2(grad_u) + 1e-60)
        return self.a1*k/torch.maximum(self.a1*omega, self.b1*self._F2(k, omega)*S)
    def _inlet_nut(self, k, omega): return k/omega

    def _update(self, dt, flux, grad_u):
        g = self.geometry
        k, omega, nut = self.k, self.second, self.nut
        CD = 2*self.alpha_omega[1]*(g.gradient(g.extend(k, self.k_boundary))*g.gradient(g.extend(omega, self.second_boundary))).sum(1)/omega
        F1 = self._F1(k, omega, CD)
        blend = lambda c: F1*c[0] + (1-F1)*c[1]
        F1b = torch.cat([F1]+[F1[b["cells"]] for b in g.boundaries]); blend_all = lambda c: F1b*c[0] + (1-F1b)*c[1]
        nut_all = torch.cat([nut, self._nut_boundary(nut)])
        S = self._production_by_nu(grad_u)
        G = self._production(nut*S)
        S = torch.minimum(S, self.c1/self.a1*self.beta_star*omega*torch.maximum(self.a1*omega, self.b1*self._F2(k, omega)*torch.sqrt(self._strain2(grad_u) + 1e-60)))
        cross = (1-F1)*CD
        omega_new = self._transport(omega, self.second_boundary, self.nu + blend_all(self.alpha_omega)*nut_all, blend(self.gamma)*S + torch.clamp(cross, min=0),
                                    blend(self.beta)*omega + torch.clamp(-cross, min=0)/omega, dt, flux, self.is_wall_cell, self._wall_average(self._wall_omega()), self.second_min)
        k = self._transport(k, self.k_boundary, self.nu + blend_all(self.alpha_k)*nut_all, torch.minimum(G, self.c1*self.beta_star*k*omega_new), self.beta_star*omega_new, dt, flux, minimum=self.k_min)
        return k, omega_new
