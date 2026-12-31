# PICT vs. OpenFOAM tutorials: conventions for every case

Work in `/home/howw/academic/PICT/test_runs/openfoam_benchmark/cases/<case>/` only. `cases/cavity/` is the worked example (run_of.py, run_pict.py).

## Tools
- `lib/ofenv.sh <cmd>` runs an OpenFOAM v2412 command. Tutorials: `/home/howw/anaconda3/envs/openfoam/tutorials`. There is no source tree, so nothing that compiles
  (`#codeStream`, coded function objects, wmake) works; `#eval`/`#calc`-free dictionaries, forceCoeffs, sampling etc. do. Compute codeStream vertices in Python.
- `lib/py_pict.sh script.py` runs Python (3.8) with PICT (one GPU job at a time, others queue).
- `lib/ofbench.py`: OpenFOAM reader (`Case`), `grid_from_cells` (PICT block grids made from the OpenFOAM mesh, so cell [j,i] IS OpenFOAM cell idx[j,i]: compare cell by
  cell, no interpolation), `pict_domain`, `pict_sim`, `advance`, `slip_update`, `add_pressure_predictor`, `errors`, `vorticity_2d`, `Raster`, `Video`, `compare_video`, colours. Read its docstrings first.
- PICT source: `/home/howw/academic/PICT` (`PISOtorch_simulation.py`, `extensions/PISOtorch.cpp` for bindings, `extensions/*.cu` kernels, `*_sample.py` for setups).

## PICT facts that matter
- Fields are [1,C,(z,)y,x], vectors in xyz order, float64 here. Grids [1,dims,(nz+1,)ny+1,nx+1]. Blocks are periodic by default. Sides: -x,+x,-y,+y,-z,+z.
- Velocity boundaries are Dirichlet only: `block.CloseBoundary(side, vel[1,dims] or [1,dims,...varying])`. Symmetry/slip: `slip_update` in the "PRE" hook.
  Outflow: varying Dirichlet updated by `PISOtorch_simulation.update_advective_boundaries` in "PRE" (see cylinder_channel_sample.py: makeVelocityVarying, balance_boundary_fluxes,
  `time_step.cuda()`). Pressure is Neumann everywhere, defined up to a constant: compare p minus its volume mean.
- 2D ConnectBlock(face, other, otherFace, axis): axis = the other block's axis (with sign) that the remaining axis maps to, "-y" = same direction, "+y" = inverted.
- Passive scalar: `scalars=1`, `domain.setScalarViscosity`, boundary `setPassiveScalar` / `setPassiveScalarType(PISOtorch.BoundaryConditionType.NEUMANN)`.
- Body force: `block.setVelocitySource(tensor[1,dims,...])` + `domain.UpdateDomainData()`, set in hook "PRE_VELOCITY_SETUP".
- `pressure_tol`/`advection_tol` are absolute RMS residuals per cell: scale with the face fluxes of the case, check with a 10x tighter value.
- KNOWN FINDING (cavity study): stock PICT has no pressure gradient in the momentum predictor. This leaves a splitting error growing with the diffusion number nu*dt/h^2 that does not
  vanish at steady state. `add_pressure_predictor` fixes it via a hook. ALWAYS run both: `stock` = PICT as shipped, and `predictor`; report both, never only the better one.
- KNOWN: wall-cell pressure gradient: PICT extrapolates p linearly to walls, OpenFOAM's zeroGradient uses p_wall = p_cell. Same-mesh differences at walls/corners come from this.

## Comparison rule (added 2026-12-31, binding for every case)
Read `lib/COMPARISON_RULE.md`: three-panel animation, metrics figure `<case>_alignment.png`, statistical check `<case>_alignment.json` with fixed limits, all through `lib/align.py`.

## Required for each case
1. `run_of.py`: copy the tutorial to `of/`, keep its physics, mesh, time step and schemes AS SHIPPED; only change output (writeInterval, writePrecision 12, ascii) and drop
   function objects that need compiling. Any extra run (longer, finer, other scheme) goes in a separate directory and is labelled as an extension, never as "the tutorial".
2. `run_pict.py`: same mesh, dt, initial and boundary conditions. Deviations (e.g. advective outflow instead of p=0) must be listed.
3. `analyze.py` -> `metrics.json`: PICT vs OpenFOAM (field errors at several times), AND both vs. an independent reference (analytical or published). Fetch published numbers from
   a real source (web), quote the URL and value; never from memory. Grid/time refinement where a difference needs explaining. A conservation check (mass, heat flux).
4. `<case>_compare.mp4` + poster via `compare_video` (main field, >= 100 frames where the case has dynamics, developed flow, whole domain, no zoom insets, real aspect ratio), and one
   `<case>_validation.png` line plot vs. reference (colours C_OF, C_PICT, C_REF; style(ax); legend; axis units; no dual axes). LOOK at the poster, 2 other frames and the plot (Read tool), fix defects.
5. `RESULTS.md` (<= 40 lines): setup table, deviations, key numbers, what explains the remaining difference (tested, not guessed), anything that failed or was not checked.

## Rules
- Do not edit the PICT repo, `lib/`, `build/`, other cases, or `/home/howw/academic/PICT-web`; no git commands that change state. If lib/ofbench.py has a bug, override it in your case and report it.
- Do not stop processes you did not start (another session runs small GPU jobs from /home/howw/academic/PICT-rans). Commands: keep each under ~100 s or run it in the background.
- OpenFOAM: at most 4 cores per case. No file above ~500 MB in total per case (delete time directories you wrote once the data is in npz).
- A mismatch honestly reported beats a match by tuning. If PICT cannot do something, say so.

## Videos: which PICT variant (added later)
`<case>_compare.mp4` shows STOCK PICT (as shipped). `<case>_compare_predictor.mp4` shows the predictor variant with the same colour scales, if its largest difference to OpenFOAM is
visibly different. Say in RESULTS.md which file shows which.

## Load limits (the machine hard-crashed on 2026-12-30 at 18:03 and again at 18:35)
At most ONE GPU job and ONE CPU job at a time over all cases, pinned to 2 cores. `py_pict.sh` takes `gpu.lock`, shared with the PICT-les and PICT-rans sessions (one GPU job at a time over
all sessions). `NOGPU=1 py_pict.sh` (no GPU visible) and `ofenv.sh` take `cpu.lock`: use NOGPU=1 for everything that does not need the GPU. They queue, so waiting is normal: run anything that takes
more than a few seconds in the background. Never bypass the wrappers, no MPI-parallel solvers, no thread pools. Rendering with other interpreters (vedo): start it from inside a py_pict.sh script.
Split long runs into restartable chunks of a few minutes and write state + recorded data to disk after each chunk (np.savez, then os.fsync), so that another crash costs little and others get turns.
