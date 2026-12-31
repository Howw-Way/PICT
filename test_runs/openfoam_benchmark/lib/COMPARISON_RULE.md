# Comparison rule: PICT vs. OpenFOAM, the same for every case

Every case answers one question, "is PICT aligned with OpenFOAM?", with three things that belong together: an animation, a metrics figure and a statistical check.
A case is finished only when all three exist and have been looked at. The limits below were fixed on 2026-12-31 before any case was evaluated with them (the cavity and Poiseuille differences were
already known in other normalisations). They are never changed per case.
Implementation: `lib/align.py` (worked examples: `cases/cavity/align_cavity.py`, `cases/planar_poiseuille/align_poiseuille.py`). Use it, do not write your own statistics. `python3 lib/check_rule.py` lists what a case still misses.

## 1. Animation: `<case>_compare.mp4`
- Three panels, same order everywhere: OpenFOAM | PICT | PICT − OpenFOAM (`ofbench.compare_video`; row layout, column layout for wide domains).
- Both solvers: same field, colour map, colour range and streamline / contour levels, same times, whole domain, real aspect ratio, no zoom insets. The range is fixed over the whole video.
- Streamlines are contours of a stream function that is constant on every wall (`cases/cavity/video.py`, `stream`), not an integral of u from one side: that leaves false spikes at the walls.
- Difference panel: diverging map, zero = neutral, symmetric range. If the range is smaller than the largest difference, say so in RESULTS.md.
- The main file shows PICT AS SHIPPED ("stock"). The variant with the pressure gradient in the predictor goes to `<case>_compare_predictor.mp4`, same colour ranges.
- Cases without a 2D field (1D profiles) animate the profile and the difference instead. 3D cases use real 3D renders in the same three-panel order.

## 2. Metrics besides the simulation: `<case>_alignment.png` and `<case>_validation.png`
`<case>_alignment.png` always has the same four panels (made by `align.py`):
1. Parity: PICT value against OpenFOAM value of every cell, with the 1:1 line.
2. How much of the volume differs by less than x (cumulative distribution of the difference), limit marked.
3. Difference over time, stock and predictor, limit marked.
4. Scorecard: every statistic divided by its limit. Left of 1 = aligned.

At least three physical quantities are compared besides the fields, at least one of them NOT derived from the plotted field alone (force, flux, wall gradient, pressure drop, frequency ...):

| flow | quantities |
|---|---|
| cavity | kinetic energy, vortex centre and strength, wall shear force on the lid |
| channel, rotating cylinders | flow rate, wall shear stress or torque, profile |
| cylinder, blockage (shedding) | mean drag, lift amplitude, Strouhal number, wake length or deficit |
| convection cells | Nusselt number, kinetic energy, number / wavelength of the cells |
| turbulence (DNS) | kinetic energy, dissipation, integral and Taylor scale, energy spectrum |

`<case>_validation.png` compares BOTH solvers with an independent reference (analytical or published).

## 3. Statistical check: `<case>_alignment.json` and the table in RESULTS.md
**Field statistics**, volume-weighted over ALL cells and all recorded times, per variable (velocity vector, pressure minus its mean, temperature):
- The initial state is an input, not a result: records with t <= t_start are left out for all variables. (Added 2026-12-31 after the first cavity evaluation: PICT starts with p = 0 where
  OpenFOAM reads p from a file, which gave pressure differences up to 6462 % at t_start. The limits were not touched.)
- NRMSE = rms(PICT − OpenFOAM) / S, with S = spatial standard deviation of the OpenFOAM field (rms over the recorded times). NRMSE = 5 % means that the difference holds 0.25 % of the variance.
- Bias / S, amplitude ratio (std PICT / std OpenFOAM) and concordance coefficient CCC (1 = identical; unlike a correlation it also drops when the slope or the offset is wrong).
- 95th percentile and maximum of the local difference, the maximum with its position.

**Limits** (NRMSE: the larger of "all times" and "last time" counts):

| verdict | field NRMSE | physical quantity, relative difference |
|---|---|---|
| ALIGNED | <= 5 % | <= 2 % |
| CLOSE | <= 10 % | <= 5 % |
| NOT ALIGNED | above | above |

The verdict of a variant is the WORST of its fields and quantities, given for stock and predictor separately. Name the item that decides.

**Which comparison fits which flow** (`kind`):
- `steady`, `transient`: cell by cell at the same time.
- `periodic` (vortex shedding): two correct solvers drift apart in phase. Compare means, amplitudes and frequency over whole periods, and the fields at equal phase; report the phase shift that was removed.
- `chaotic` (turbulence, convection that does not settle): cell-by-cell differences mean nothing after a short time. Compare time or volume averages with confidence intervals that account for
  correlated samples, by an EQUIVALENCE test: ALIGNED only if the whole 90 % interval of the difference lies within ±5 %, CLOSE within ±10 %, NOT ALIGNED if it lies entirely outside ±10 %,
  otherwise INCONCLUSIVE (run longer). "No significant difference" is not evidence of alignment. One realisation of a decaying flow needs identical initial fields.

**No p-values for deterministic fields.** Cells of one simulation are not independent samples; with enough cells any difference is "significant". Size against a fixed limit decides.

## 4. Rules that keep the verdict honest
- The whole domain decides. Numbers without some cells (corner singularities, sponge zones) may be added, with the reason and the share of the volume left out, never instead.
- Aligned is not the same as accurate: always give the error of BOTH solvers against the independent reference, and, where a refinement exists, OpenFOAM's own discretisation error on the
  tutorial mesh (`u_num`). A difference smaller than `u_num` cannot be blamed on either code; this is stated, it does not change the verdict.
- Show that the check can fail: a control with a known wrong answer (another Reynolds number, another time, a wrong boundary value) goes through the same statistics and must come out NOT ALIGNED.
- Tolerances, probes and time windows are chosen before looking at the verdict. A result over a limit is reported and explained by a test, not tuned away.
