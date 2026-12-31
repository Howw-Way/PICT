# Lid-driven cavity (icoFoam tutorials cavity, cavityFine, cavityGrade, cavityHighRe, cavityClipped)
Same mesh (read from the OpenFOAM mesh), time step, viscosity and start state as the tutorials; icoFoam schemes as shipped. PICT: double precision, 2 correctors.
Deviations: cavityFine, Grade and Clipped start from the OpenFOAM velocity at 0.5 s; cavityHighRe continues from PICT's own Re = 10 result, as the tutorial does with OpenFOAM's.
"stock" = PICT as shipped. "predictor" = the same with the old pressure gradient in the momentum predictor (added through a hook, PICT unchanged).

## Alignment check (lib/COMPARISON_RULE.md; limits: fields 5 / 10 %, quantities 2 / 5 %)
Fields: rms difference to OpenFOAM in % of the spatial standard deviation of the OpenFOAM field (about 0.25 m/s for the velocity), whole domain. Last three quantities at the end time.

| case | PICT | velocity | pressure | kinetic energy | lid shear force | vortex strength | verdict (decided by) |
|---|---|---|---|---|---|---|---|
| cavity, Re 10, 20x20 | stock | 7.0 % | 13.7 % | -5.5 % | +9.4 % | -2.6 % | **NOT ALIGNED** (lid shear force) |
|  | predictor | 4.0 % | 4.9 % | -0.3 % | +3.2 % | -0.2 % | **CLOSE** (lid shear force) |
| cavityFine, Re 10, 41x41 | stock | 6.0 % | 27.3 % | -4.5 % | +15.0 % | -1.4 % | **NOT ALIGNED** (lid shear force) |
|  | predictor | 1.9 % | 4.8 % | -0.1 % | +2.6 % | -0.0 % | **CLOSE** (lid shear force) |
| cavityGrade, Re 10, 20x20 graded | stock | 3.9 % | 6.8 % | +0.9 % | +5.05 % | +1.7 % | **NOT ALIGNED** (lid shear force) |
|  | predictor | 3.0 % | 4.1 % | -0.1 % | +3.1 % | +0.1 % | **CLOSE** (lid shear force) |
| cavityHighRe, Re 100, 20x20 | stock | 5.5 % | 6.9 % | -4.0 % | +3.5 % | -2.9 % | **CLOSE** (kinetic energy) |
|  | predictor | 4.7 % | 5.3 % | -0.0 % | +2.8 % | -0.1 % | **CLOSE** (lid shear force) |
| cavityClipped, Re 10, 336 cells | stock | 7.7 % | 17.4 % | -6.1 % | +9.4 % | -2.2 % | **NOT ALIGNED** (lid shear force) |
|  | predictor | 4.3 % | 4.6 % | -0.4 % | +3.1 % | -0.2 % | **CLOSE** (lid shear force) |

- The vortex centre agrees within 0.6 % of the cavity width in all runs. All controls (Reynolds number wrong by a factor of 10) are detected: 21 to 25 %. Every number: `<case>_alignment.json`.
- **Why stock is not aligned at Re = 10:** its momentum predictor has no pressure gradient. The splitting error grows with nu dt/h2 and stays in the steady state. Tested: adding the term
  brings the kinetic energy from -4.5...-6.1 % to -0.1...-0.4 % (uniform meshes), and restores second-order convergence (`cavity_validation.png`, right).
- **What is left with the predictor** sits in the two lid corners: without the outer 10 % of the lid on each side the lid force agrees within 0.35 % (stock: 0.6 to 22 %). The two codes set the wall
  pressure differently (PICT extrapolates it, OpenFOAM copies the cell value). The force on the whole lid grows with refinement (corner singularity), so it only compares codes on the same mesh.
- **Difference against OpenFOAM's own mesh error:** 20x20 icoFoam is off by 7.1 % (Re 10) and 8.5 % (Re 100) of the same scale from its grid-extrapolated solution. So the stock velocity difference
  (7.0 % and 5.5 %) is no larger than that. Error against the extrapolated solution at Re 10 in lid speeds, 20x20 / 80x80: OpenFOAM 0.0176 / 0.0013, stock 0.0224 / 0.0117, predictor 0.0117 / 0.0008.

## Independent reference: Ghia, Ghia & Shin 1982, Re = 100, 20x20, rms deviation in lid speeds (u / v centre line)
OpenFOAM 0.0080 / 0.0069, stock 0.0124 / 0.0079, predictor 0.0085 / 0.0077. The u values were checked against an independent copy of the table, the v values were not.

## Files and limits
`<case>_compare.mp4` = stock, `<case>_compare_predictor.mp4` = predictor. The difference panel is clipped at 0.05 m/s; the largest differences (lid corners) are 0.12 to 0.16 m/s.
`<case>_alignment.png`, `cavity_validation.png`, `metrics.json`. Pressure tolerance 100x tighter changes the velocity by at most 2.9e-8. Pending: PICT on 80x80 at Re = 100 (`run80.sh`).
