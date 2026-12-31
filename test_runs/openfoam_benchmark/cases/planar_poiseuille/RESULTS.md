# planarPoiseuille, setup "Stokes" (pimpleFoam/laminar): start-up of Newtonian plane Poiseuille flow
The "Maxwell" setup (viscoelastic stress model) is out of scope: PICT has no such model. The compiled `WatersKing` utility is replaced by `exact.py`.

| | OpenFOAM (tutorial as shipped) | PICT |
|---|---|---|
| domain, mesh | 0 < y < 1 m, 1 x 40 cells, grading 4 from the wall | same y mesh, 4 identical columns in x (PICT needs >= 3 cells per direction) |
| centreline | symmetryPlane | `full_*`: mirrored channel, 80 cells, exact symmetry; `half_*`: tutorial domain with lib `slip_update`; `extrap_*`: 2u^n - u^(n-1) |
| nu, source, dt, end | 0.1, 5 m/s2, 5e-3 s, 2 s | same (source through `setVelocitySource`) |
| time scheme | backward (2nd order), 15 outer x 3 correctors | implicit Euler, 2 correctors |

Reference: Fourier series for u_t = K + nu u_yy, u(0) = 0, u_y(h) = 0. Checked: PDE residual < 2e-7 K, agrees with an independent Chebyshev / matrix-exponential solution to 4e-12.

| at t = 2 s | exact | OpenFOAM | PICT mirrored (stock = predictor) | PICT slip_update (stock = predictor) |
|---|---|---|---|---|
| u at the probe cell [m/s] | 9.25664 | 9.25714 (+5.4e-5) | 9.25217 (-4.8e-4) | 8.80833 (**-4.8e-2**) |
| profile error, rel. L2 | - | 6.9e-5 | 5.0e-4 | 3.1e-2 |
| flow rate error | - | +1.8e-4 | -3.7e-4 | -2.7e-2 |
| L2 error at t = 0.25 s | - | 2.3e-4 | 1.3e-3 | 4.2e-2 |
| L2 difference to OpenFOAM | - | - | 5.4e-4 | 3.1e-2 |

- Stock and predictor PICT are identical (difference 1e-12): there is no pressure gradient, so the known splitting error does not appear here.
- **Lagged symmetry condition.** PICT has only Dirichlet velocities; `slip_update` sets the centreline value from the previous step. That is a spurious drag nu (u^(n+1) - u^n)/(h/2) on the last cell,
  i.e. extra inertia nu dt/(h/2). The error is first order in dt (3.1e-2, 1.6e-2, 8.1e-3 for dt, dt/2, dt/4) and vanishes only in steady state. Mirroring the channel, or extrapolating the
  boundary value in time (5.4e-4), removes it. The momentum budget shows the drag: residual 2e-2 K with slip_update, 8e-13 K for the mirrored channel, 1.6e-5 K for OpenFOAM.
- **What explains the rest** (tested with 1D replicas of the two schemes, `model1d.py`): mirrored PICT equals "implicit Euler + face metric = mean of the two cells' 1/h" to 5e-12, slip_update PICT equals
  the same with a lagged centreline to 1e-11; OpenFOAM equals "backward + 1/|d|" to 3.5e-6 (its solver tolerance is 1e-6). Euler against backward alone gives 4.7e-4, the face metric alone 7e-5.
  OpenFOAM with Euler (extension `euler`) has 4.3e-4, the same size as PICT's 5.0e-4. PICT's time error is first order: 5.0e-4, 2.6e-4, 1.5e-4.
- Spatial error of the two fluxes at small dt (replicas, 20/40/80/160 cells): second order for both; at 40 cells 4.2e-5 (PICT flux) and 7.0e-5 (OpenFOAM flux).
- Extension to t = 25 s (exact 24.9328 at the probe cell): OpenFOAM 24.9458, PICT mirrored 24.9379, slip_update 24.9214.
- 10x tighter PICT tolerances change nothing visible in 8 digits; transverse velocity < 1e-14 in both.

Files: `planar_poiseuille_compare.mp4` + `_poster.png` (profiles u(y,t), because the 2D field is x-invariant; STOCK PICT; no `_compare_predictor.mp4`, it would be identical),
`planar_poiseuille_validation.png`, `metrics.json`. Scripts: `run_of.sh` / `run_of.py`, `convert_of.py`, `run_pict.py`, `analyze.py`, `render.py`, `exact.py`, `model1d.py`.
Not done: 2-rank run as in `Allrun-parallel` (serial only, load limits), Maxwell setup.

## Alignment check (lib/COMPARISON_RULE.md), `planar_poiseuille_alignment.png` / `.json`
NRMSE and differences of the field in % of the spatial standard deviation of the OpenFOAM velocity; the last column is not PICT itself but the symmetry workaround of this benchmark.

| | OpenFOAM | PICT stock | PICT with lagged symmetry condition |
|---|---|---|---|
| velocity: NRMSE all times / last | - | 0.17 / 0.25 % **ALIGNED** | 9.60 / 14.58 % **NOT ALIGNED** |
| velocity: bias, amplitude ratio, CCC | - | 0.15 %, 1.000, 1.0000 | 6.34 %, 0.953, 0.9952 |
| velocity: 95th percentile / max difference | - | 0.28 / 0.32 % | 22 / 29 % |
| flow rate [m²/s], reference 6.6365 | 6.6377 | 6.6341 (-0.05 %) **ALIGNED** | 6.4575 (-2.71 %) **CLOSE** |
| wall shear stress [m²/s²], reference 2.5204 | 2.5199 | 2.5194 (-0.02 %) **ALIGNED** | 2.4968 (-0.92 %) **ALIGNED** |
| centreline velocity [m/s], reference 9.2566 | 9.2571 | 9.2522 (-0.05 %) **ALIGNED** | 8.8083 (-4.85 %) **CLOSE** |
| **overall (worst item)** | | **ALIGNED** (velocity) | **NOT ALIGNED** (velocity) |
| control: exact solution with twice the viscosity | | NRMSE 54 %: detected, NOT ALIGNED | |
