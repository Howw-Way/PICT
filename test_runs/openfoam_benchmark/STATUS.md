# OpenFOAM benchmark: status on 2026-12-31 and how to continue on another machine

Goal: run PICT on the official OpenFOAM v2412 laminar / DNS tutorials, compare cell by cell, report with one animation per case. Read `lib/README.md` (conventions) and `lib/COMPARISON_RULE.md` (binding
rule for every case) first. `python3 lib/check_rule.py` lists what each case still misses. All runs were stopped on 2026-12-31; the workstation crashed three times under this load.

## Cases
| case | OpenFOAM | PICT | next step |
|---|---|---|---|
| `cavity` (5 variants) | done | done | see "Cavity leftovers" |
| `planar_poiseuille` | done | done | none |
| `rotating_cylinders` | done (`of_npz/`) | only a check run, `pict/ckpt_chk_p40_restart.npz` | `./q.sh` (all PICT runs, restartable), then `analyze.py`, `align_rotating.py`, `plot.py`, `render.py`, RESULTS.md |
| `cylinder2D` | tutorial done; extension to t = 800 s with shedding done | none; pressure solver unclear, see below | `test_solver.py`, then `run_pict.sh` |
| `porous_blockage` | done (`of_npz/`) | `tutorial_long:stock` done; `linP_D1000:stock:of:end200` at step 1145 of 4000 (checkpoint) | `./batch.sh <runs>` continues from the checkpoint; then `stats.py`, `analyze.py`, `plot.py`, `video.py` |
| `benard_cells` | done: tutorial, longer, linear scheme (`of_npz/`) | tutorial, stock only | tolerance check `_tol.py`, predictor variant, longer run, analysis, video |
| `boxturb_dns` | tutorial and most extensions done | none | repeat the damaged runs below, then `run_pict.py` |
| `offset_cylinder` | tutorial, dt/2, dt/4, Newtonian done (`data/`) | none | mesh and viscosity tests (`test_mesh.py`, `test_viscosity.py`), then PICT runs (`pc.py` has the setup) |

The scripts of the six open cases are unfinished work: they parse, but their results have not been reviewed. `metrics.json` in `cylinder2D` and `porous_blockage` holds OpenFOAM numbers only or partial data.

**Damaged by the crashes (empty files), repeat before use:** `boxturb_dns/of/`: `ext_unforced_linear_tight.npz`, `ref_dt2_cubic`, `ref_dt4_cubic`, `ref_dt8_cubic`, `tg3d_n64_cubic`, `tg3d_n64_linear`;
`offset_cylinder/of/`: `dt8`, `newton2`. All other npz files written shortly before the crashes passed a zip check.

**Cavity leftovers:** `./render_all.sh` (the stock videos of cavity, cavityHighRe and cavityClipped have the corrected streamlines; the other seven still have the older ones, which can show false spikes at
the walls) and `./run80.sh` (Re = 100 on 80 x 80, 200 of 2000 steps done, optional).

## Findings so far
- Stock PICT has no pressure gradient in the momentum predictor. The splitting error grows with nu dt/h2 and stays in the steady state. `ofbench.add_pressure_predictor` adds it through a hook.
- `ofbench.slip_update` (symmetry planes, a workaround of this benchmark) lags one step: a spurious drag, first order in dt, zero in steady state. Better: mirror the domain, or extrapolate the wall value 2u^n - u^(n-1).
- `cylinder2D`: PICT's pressure CG stops converging at tight tolerances. The assembled matrix is not symmetric on this mesh (up to 5 % of the diagonal), although CG needs symmetry. At tolerance 1e-9 the true
  residual of CG was 6.5e-7, that of BiCG 8e-9 (`probe_solver.py`, `probe_matrix.py`). Not followed up yet; `run_pict.py` has the options solver=lu|cg|bicg.
- `offset_cylinder`: with a tighter pressure tolerance the tutorial's OpenFOAM run diverges at its own time step (0.0025 s); it is stable at half of it (`data/of_stability.txt`).

## What is not in git
Data (npz, checkpoints), OpenFOAM run directories (`of/`), logs, and the OpenFOAM sources used for `boxturb_dns/of_build/build.sh` (GPL; its header says where to download them). About 2 GB, all under
`test_runs/openfoam_benchmark/`. `test_runs/` is in `.gitignore`, so new files here need `git add -f`.

## Running elsewhere
Export before calling `lib/py_pict.sh` or `lib/ofenv.sh` (defaults: `lib/site.sh`):

    export BENCH_PYTHON=.../bin/python     # torch, numpy, scipy, matplotlib (used here: Python 3.8, torch 1.13, CUDA 11.7)
    export PICT_EXT=.../pict_ext           # directory with PISOtorch*.so, compiled from extensions/ on that machine
    export OPENFOAM_ENV=.../envs/openfoam  # conda environment with OpenFOAM v2412
    export FFMPEG=.../ffmpeg               # with libx264
    export BENCH_CORES= BENCH_HOLD=1       # inside a batch job: no core pinning, no job queue, no temperature gate

- The compiled PICT extension cannot be copied to another GPU or Python version. With torch 1.13, enable the commented-out `nullopt_t` caster at the top of `extensions/PISOtorch.cpp` in the build copy.
- `BENCH_HOLD=1` removes the one-job-at-a-time queue: start independent cases as separate jobs, but never the same case twice.
- Tested only on the workstation, including the settings in the last line. The other settings have not been tried on another machine.
