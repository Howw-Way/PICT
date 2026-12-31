"""Statistical alignment check PICT vs. OpenFOAM, the same for every case (rules and limits: COMPARISON_RULE.md). numpy only, no GPU.

    from align import Alignment
    A = Alignment("cavity", "Lid-driven cavity, Re = 10", kind="transient", t_start=0.0)
    A.field("velocity", t, U_of, {"stock": U_a, "predictor": U_b}, vol, unit="m/s", centres=xy, u_num=...)   # arrays [nt, n_cells] or [nt, n_cells, c]
    A.field("pressure", t, p_of, {...}, vol, demean=True)
    A.quantity("kinetic energy", of_value, {"stock": .., "predictor": ..}, unit="J/kg")                          # physical quantity (deterministic)
    A.mean("drag coefficient", t, cd_of, {"stock": (t_a, cd_a), ...})                                              # mean of a chaotic / fluctuating signal, equivalence test
    A.control("Re = 100 instead of 10", U_of, U_wrong, vol)                                                        # must come out NOT ALIGNED
    A.finish()                                                                                                      # alignment.json, <case>_alignment.png, printed markdown table
"""
import json, os, sys
import numpy as np

LIM_FIELD, LIM_QTY, LIM_MEAN = (0.05, 0.10), (0.02, 0.05), (0.05, 0.10) # (ALIGNED, CLOSE), fixed for all cases, see COMPARISON_RULE.md
VERDICTS = ("ALIGNED", "CLOSE", "NOT ALIGNED", "INCONCLUSIVE")
RANK = {"ALIGNED": 0, "CLOSE": 1, "INCONCLUSIVE": 2, "NOT ALIGNED": 3}
KINDS = ("steady", "transient", "periodic", "chaotic")

def verdict(x, lim): return "NOT ALIGNED" if not np.isfinite(x) or x > lim[1] else "CLOSE" if x > lim[0] else "ALIGNED"

def _prep(a, vol, demean):
    a = np.asarray(a, float)
    if a.ndim == 2 and a.shape == (len(vol), len(vol)): raise ValueError("ambiguous shape: as many times as cells, pass [nt, n_cells, 1]")
    if a.shape[-1] == len(vol) and a.ndim < 3: a = a[..., None] # scalar field without component axis
    if a.ndim == 2: a = a[None]
    assert a.ndim == 3 and a.shape[1] == len(vol), ("expected [nt, n_cells(, c)]", a.shape, len(vol))
    if demean: a = a - np.einsum("tnc,n->tc", a, vol/vol.sum())[:, None]
    return a

def field_stats(P, O, vol, demean=False, centres=None):
    """Volume-weighted statistics of P (PICT) against O (OpenFOAM), [nt, n_cells(, c)]. S = spatial standard deviation of O (all components together), rms over the times."""
    vol = np.asarray(vol, float); P, O = _prep(P, vol, demean), _prep(O, vol, demean); assert P.shape == O.shape, (P.shape, O.shape)
    w = vol/vol.sum(); m = lambda a: np.einsum("tnc,n->tc", a, w); D = P - O; mP, mO, mD = m(P), m(O), m(D)
    vP, vO = [np.maximum((m(a**2) - b**2).sum(1), 0) for a, b in ((P, mP), (O, mO))]; msd = m(D**2).sum(1); S = np.sqrt(vO.mean())
    loc = np.sqrt((D**2).sum(2)); k = np.unravel_index(loc.argmax(), loc.shape)
    x = np.sort(loc.ravel()); o = np.argsort(loc.ravel()); c = np.cumsum(np.tile(w, len(loc))[o])/len(loc)
    r = dict(S=S, nrmse=np.sqrt(msd.mean())/S, nrmse_last=np.sqrt(msd[-1])/S, bias=np.sqrt((mD.mean(0)**2).sum())/S, amplitude_ratio=np.sqrt(vP.sum()/vO.sum()),
             ccc=1 - msd.sum()/max((vP + vO + ((mP - mO)**2).sum(1)).sum(), 1e-300), p95=x[np.searchsorted(c, 0.95)]/S, max=loc.max()/S, max_time_index=int(k[0]), max_cell=int(k[1]))
    if centres is not None: r["max_position"] = [float(v) for v in np.asarray(centres)[k[1]]]
    r["score"] = max(r["nrmse"], r["nrmse_last"]); r["verdict"] = verdict(r["score"], LIM_FIELD)
    return r, dict(nrmse_t=np.sqrt(msd)/S, x=x/S, cdf=c)

def mean_ci(x, dt=1.0):
    """Mean of a stationary, correlated signal: (mean, standard error, integral time scale, number of independent samples). Autocorrelation summed until
    the window exceeds 5 integral times (Sokal), so consecutive samples are not counted as independent."""
    x = np.asarray(x, float); n = len(x); y = x - x.mean(); v = (y**2).mean()
    if v <= 1e-28*max(x.mean()**2, 1e-300): return float(x.mean()), 0.0, 0.0, n
    f = np.fft.rfft(y, 2*n); rho = np.fft.irfft(f*np.conj(f))[:n]/(n*v); tau = 2*np.cumsum(rho) - 1 # integrated autocorrelation time in samples (1 = uncorrelated)
    win = np.nonzero(np.arange(n) >= 5*np.maximum(tau, 1))[0]; tau = float(max(tau[win[0]] if len(win) else n, 1.0)); neff = n/tau
    return float(x.mean()), float(np.sqrt(v/max(neff - 1, 1e-9))), tau*dt/2, float(neff)

def equivalence(a, b, scale=None, lim=LIM_MEAN):
    """Equivalence test (two one-sided tests at 5 %) of the means of two correlated signals. b = OpenFOAM. Differences relative to scale (default |mean b|)."""
    from scipy.stats import t as student
    (ma, sa, ta, na), (mb, sb, tb, nb) = mean_ci(a), mean_ci(b); s = abs(mb) if scale is None else scale; se = np.hypot(sa, sb); d = ma - mb
    df = se**4/max(sa**4/max(na - 1, 1) + sb**4/max(nb - 1, 1), 1e-300) if se > 0 else 1e9
    h = student.ppf(0.95, max(df, 1))*se; lo, hi = (d - h)/s, (d + h)/s; far = max(abs(lo), abs(hi)); near = 0 if lo <= 0 <= hi else min(abs(lo), abs(hi))
    v = "INCONCLUSIVE" if min(na, nb) < 8 else "ALIGNED" if far <= lim[0] else "CLOSE" if far <= lim[1] else "NOT ALIGNED" if near > lim[1] else "INCONCLUSIVE"
    return dict(OpenFOAM=mb, PICT=ma, rel_diff=d/s, ci90=[lo, hi], n_independent=[nb, na], score=far, verdict=v)

class Alignment:
    def __init__(self, case, title, kind, t_start=None, outdir=".", time_label="time [s]"):
        """t_start: time of the initial state. Records with t <= t_start are inputs, not results, and are left out (COMPARISON_RULE.md, section 3)."""
        assert kind in KINDS; self.case, self.title, self.kind, self.out, self.time_label = case, title, kind, outdir, time_label; self.t_start = t_start; self.f, self.q, self.c, self.notes = {}, {}, {}, []

    def field(self, name, t, of, pict, vol, unit="", demean=False, centres=None, u_num=None, labels=None):
        """u_num: rms discretisation error of OpenFOAM on this mesh, same unit as the field (from a refinement), only shown for context. labels: names of the components."""
        assert self.kind != "chaotic", "cell-by-cell comparison is meaningless for a chaotic flow: use mean() and spectra"
        t = np.atleast_1d(np.asarray(t, float))
        if len(t) > 1:
            assert self.t_start is not None, "give t_start, the time of the initial state"
            keep = t > self.t_start + 1e-9*max(np.ptp(t), 1e-300); assert keep.any(); of = np.asarray(of)[keep]; pict = {k: np.asarray(P)[keep] for k, P in pict.items()}; t = t[keep]
        e = self.f[name] = dict(unit=unit, t=t, vol=np.asarray(vol, float), of=_prep(of, vol, demean), pict={}, stats={}, curves={}, labels=labels)
        for k, P in pict.items(): e["stats"][k], e["curves"][k] = field_stats(P, of, vol, demean, centres); e["pict"][k] = _prep(P, vol, demean)
        e["u_num"] = None if u_num is None else float(u_num)/next(iter(e["stats"].values()))["S"]
        return e["stats"]

    def quantity(self, name, of, pict, unit="", scale=None, ref=None, derived_from_field=True):
        """Physical quantity. scale: for quantities near zero (default |OpenFOAM|). ref: independent reference value. derived_from_field=False: force, flux, wall gradient, pressure drop, frequency."""
        s = abs(of) if scale is None else scale; st = {}
        for k, v in pict.items(): r = abs(v - of)/s; st[k] = dict(OpenFOAM=float(of), PICT=float(v), rel_diff=float((v - of)/s), score=float(r), verdict=verdict(r, LIM_QTY))
        self.q[name] = dict(unit=unit, stats=st, ref=ref, lim=LIM_QTY, independent=not derived_from_field)

    def mean(self, name, of, pict, unit="", scale=None, ref=None, derived_from_field=True):
        """Mean of a fluctuating signal by equivalence test: of = samples (equidistant, start-up removed), pict = {variant: samples}."""
        self.q[name] = dict(unit=unit, stats={k: equivalence(v, of, scale) for k, v in pict.items()}, ref=ref, lim=LIM_MEAN, independent=not derived_from_field)

    def control(self, name, of, wrong, vol=None, demean=False):
        """Known wrong answer through the same statistics. With vol: field, without: fluctuating signals. Must be NOT ALIGNED."""
        s = field_stats(wrong, of, vol, demean)[0] if vol is not None else equivalence(wrong, of); s["detected"] = s["verdict"] == "NOT ALIGNED"; self.c[name] = s

    def variants(self): return list(dict.fromkeys(k for e in list(self.f.values()) + list(self.q.values()) for k in e["stats"]))

    def overall(self, k):
        r = [(RANK[e["stats"][k]["verdict"]], e["stats"][k]["score"]/L[0], n) for D, L0 in ((self.f, LIM_FIELD), (self.q, None)) for n, e in D.items() for L in (L0 or e["lim"],) if k in e["stats"]]
        w = max(r); return dict(verdict=[v for v in VERDICTS if RANK[v] == w[0]][0], decided_by=w[2])

    def table(self):
        V = self.variants(); L = ["| | OpenFOAM | " + " | ".join("PICT %s" % k for k in V) + " |", "|---|---|" + "---|"*len(V)]
        for n, e in self.f.items():
            L.append("| %s: NRMSE all times / last | %s | " % (n, "own mesh error %.1f %%" % (100*e["u_num"]) if e["u_num"] is not None else "-") + " | ".join("%.2f / %.2f %% **%s**" % (100*s["nrmse"], 100*s["nrmse_last"], s["verdict"]) for s in (e["stats"][k] for k in V)) + " |")
            L.append("| %s: bias, amplitude ratio, CCC | - | " % n + " | ".join("%.2f %%, %.3f, %.4f" % (100*s["bias"], s["amplitude_ratio"], s["ccc"]) for s in (e["stats"][k] for k in V)) + " |")
            L.append("| %s: 95th percentile / max difference | - | " % n + " | ".join("%.2g / %.2g %%" % (100*s["p95"], 100*s["max"]) for s in (e["stats"][k] for k in V)) + " |")
        for n, e in self.q.items():
            o = next(iter(e["stats"].values()))["OpenFOAM"]
            L.append("| %s%s%s | %.5g | " % (n, " [%s]" % e["unit"] if e["unit"] else "", ", reference %.5g" % e["ref"] if e["ref"] is not None else "", o) + " | ".join(
                "%.5g (%+.2f %%%s) **%s**" % (s["PICT"], 100*s["rel_diff"], ", 90 %% interval %+.1f to %+.1f %%" % tuple(100*np.array(s["ci90"])) if "ci90" in s else "", s["verdict"]) for s in (e["stats"][k] for k in V)) + " |")
        L.append("| **overall (worst item)** | | " + " | ".join("**%s** (%s)" % (o["verdict"], o["decided_by"]) for o in map(self.overall, V)) + " |")
        for n, s in self.c.items(): L.append("| control: %s | | %s: %s |" % (n, "NRMSE %.0f %%" % (100*s["nrmse"]) if "nrmse" in s else "difference %+.0f %%" % (100*s["rel_diff"]), "detected, NOT ALIGNED" if s["detected"] else "**NOT DETECTED: the check is blind here**") + " |"*(len(V) - 1))
        return "\n".join(L)

    def finish(self, figure=True):
        warn = []
        if len(self.q) < 3: warn.append("only %d physical quantities, the rule asks for at least 3" % len(self.q))
        if not any(e["independent"] for e in self.q.values()): warn.append("no quantity that is independent of the plotted field (force, flux, wall gradient, pressure drop, frequency)")
        if not self.c: warn.append("no control with a known wrong answer")
        warn += ["control not detected: " + n for n, s in self.c.items() if not s["detected"]]
        J = dict(case=self.case, title=self.title, kind=self.kind, t_start=self.t_start, limits=dict(field_nrmse=LIM_FIELD, quantity=LIM_QTY, mean_equivalence=LIM_MEAN), overall={k: self.overall(k) for k in self.variants()},
                 fields={n: dict(unit=e["unit"], openfoam_mesh_error=e["u_num"], **e["stats"]) for n, e in self.f.items()}, quantities={n: dict(unit=e["unit"], reference=e["ref"], independent_of_field=e["independent"], **e["stats"]) for n, e in self.q.items()}, controls=self.c, rule_violations=warn)
        def conv(o): return o.item() if isinstance(o, (np.floating, np.integer, np.bool_)) else o.tolist()
        with open(os.path.join(self.out, self.case + "_alignment.json"), "w") as h: json.dump(J, h, indent=1, default=conv); h.flush(); os.fsync(h.fileno())
        if figure: self.figure()
        print(self.title + "\n" + self.table()); [print("RULE VIOLATION:", w) for w in warn]; return J

    # ------------------------------------------------------------ figure: parity | distribution | over time | scorecard
    def figure(self):
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.lines import Line2D; import ofbench as B
        V = self.variants(); COL = dict(zip(V, (B.C_PICT, "#00b894", "#8a63d2"))); LS = dict(zip(V, ("-", (0, (4, 1.6)), (0, (1.5, 1.5))))); MK = dict(zip(V, "osD")); LW = 2.0
        nice = lambda k: {"stock": "PICT as shipped", "predictor": "PICT + pressure predictor"}.get(k, "PICT " + k)
        lab = lambda s: s[0].upper() + s[1:]; n_items = len(self.f) + len(self.q); has = bool(self.f)
        fig = plt.figure(figsize=(16, 4.6) if has else (9, 4.6), dpi=120, facecolor=B.BG); W = fig.get_figwidth()
        gs = fig.add_gridspec(1, 4 if has else 1, width_ratios=[1, 1, 1, 1.05] if has else [1], left=0.045 if has else 0.3, right=0.985, top=0.80, bottom=0.135, wspace=0.27)
        o = self.overall(V[0]); fig.text(0.012, 0.95, self.title, fontsize=13, color=B.INK, va="center")
        fig.text(0.012, 0.895, "     ".join("%s: %s (decided by %s)" % (nice(k), q["verdict"], q["decided_by"]) for k, q in ((k, self.overall(k)) for k in V)), fontsize=10, color=B.MUTED, va="center")
        axs = [fig.add_subplot(gs[0, i]) for i in range(4 if has else 1)]
        if has:
            name, e = next(iter(self.f.items())); ax = axs[0]; O = e["of"]; nt = len(O); rng = np.random.RandomState(0); lo, hi = O.min(), O.max()
            for k in V: # cells of all times (sample of at most 6000 points per variant)
                P = e["pict"][k]; i = np.arange(O.size) if O.size <= 6000 else rng.choice(O.size, 6000, replace=False)
                ax.plot(O.ravel()[i], P.ravel()[i], ls="none", marker=MK[k], ms=2.6, mew=0, color=COL[k], alpha=0.5, rasterized=True); lo, hi = min(lo, P.min()), max(hi, P.max())
            d = 0.04*(hi - lo); ax.plot([lo - d, hi + d], [lo - d, hi + d], color=B.C_REF, lw=1, zorder=1); ax.set_xlim(lo - d, hi + d); ax.set_ylim(lo - d, hi + d); u = " [%s]" % e["unit"] if e["unit"] else ""
            ax.set_xlabel("%s, OpenFOAM%s" % (name, u)); ax.set_ylabel("%s, PICT%s" % (name, u)); ax.set_title("Cell by cell (line: identical)", loc="left", fontsize=10.5)
            ax = axs[1]
            for k in V:
                c = e["curves"][k]; j = np.unique(np.linspace(0, len(c["x"]) - 1, 3000).astype(int)); ax.plot(np.maximum(100*c["x"][j], 1e-3), 100*c["cdf"][j], color=COL[k], ls=LS[k], lw=LW)
            ax.set_xscale("log"); xs = np.concatenate([100*e["curves"][k]["x"] for k in V]); ax.set_xlim(max(np.percentile(xs, 2), 1e-3), 1.3*max(xs.max(), 6)); ax.set_ylim(0, 101)
            ax.axvline(100*LIM_FIELD[0], color=B.MUTED, lw=1, ls=(0, (3, 3))); ax.set_xlabel("difference in %s [%% of its spatial std]" % name); ax.set_ylabel("share of the volume below [%]"); ax.set_title("How much of the volume agrees (dashed: 5 %)", loc="left", fontsize=10.5)
            ax = axs[2]; ymax = 0
            for k in V:
                y = 100*e["curves"][k]["nrmse_t"]; ymax = max(ymax, y.max()); one = nt == 1
                ax.plot(e["t"], y, color=COL[k], ls="none" if one else LS[k], marker=MK[k] if one else None, ms=8, lw=LW)
            top = max(1.15*ymax, 6.0); ax.set_ylim(0, top); ax.axhline(100*LIM_FIELD[0], color=B.MUTED, lw=1, ls=(0, (3, 3)))
            if 100*LIM_FIELD[1] < top: ax.axhline(100*LIM_FIELD[1], color=B.MUTED, lw=1, ls=(0, (1, 3)))
            if e["u_num"] is not None and 100*e["u_num"] < 1.5*top:
                ax.set_ylim(0, max(top, 115*e["u_num"])); ax.axhline(100*e["u_num"], color=B.C_OF, lw=1.2); ax.text(0.98, 100*e["u_num"], "OpenFOAM's own mesh error", color=B.MUTED, fontsize=8.5, ha="right", va="bottom", transform=ax.get_yaxis_transform())
            ax.set_xlabel(self.time_label); ax.set_ylabel("rms difference in %s [%% of std]" % name); ax.set_title("Difference over time (dashed: 5 %)", loc="left", fontsize=10.5)
        ax = axs[-1]; rows = [(n + ", field", e["stats"], LIM_FIELD) for n, e in self.f.items()] + [(n, e["stats"], e["lim"]) for n, e in self.q.items()]; XL = 1e-3; allx = []
        for r, (n, st, lim) in enumerate(rows):
            for j, k in enumerate(V):
                if k not in st: continue
                x = max(st[k]["score"]/lim[0], XL); allx.append(x); ax.plot(x, r + (j - (len(V) - 1)/2)*0.24, MK[k], ms=8, color=COL[k], mec="w", mew=1, clip_on=False, zorder=3)
        ax.set_xscale("log"); ax.set_xlim(min(allx)/2, max(max(allx)*2, 5)); ax.set_ylim(len(rows) - 0.4, -0.6); ax.axvspan(ax.get_xlim()[0], 1, color="#eef5ef", zorder=0, lw=0); ax.axvline(1, color=B.MUTED, lw=1, ls=(0, (3, 3)))
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([lab(n) for n, *_ in rows]); ax.set_xlabel("difference / limit for ALIGNED"); ax.set_title("Scorecard (shaded: aligned)", loc="left", fontsize=10.5)
        for a in axs: B.style(a)
        axs[-1].tick_params(axis="y", length=0, labelsize=9)
        h = [Line2D([], [], color=COL[k], ls=LS[k], lw=LW, marker=MK[k], ms=6, mec="w") for k in V]; fig.legend(h, [nice(k) for k in V], loc="center right", bbox_to_anchor=(0.988, 0.94), ncol=len(V), frameon=False, fontsize=10)
        fig.canvas.draw(); r = fig.canvas.get_renderer() # move the scorecard so that its labels fit between the neighbouring panel and the axis
        tl = max(t.get_window_extent(r).width for t in ax.get_yticklabels())/fig.bbox.width; p = ax.get_position(); left = (axs[-2].get_position().x1 + 0.012 + tl + 0.006) if has else 0.02 + tl
        if left > p.x0: ax.set_position([left, p.y0, p.x1 - left, p.height])
        fig.savefig(os.path.join(self.out, self.case + "_alignment.png"), facecolor=B.BG); plt.close(fig)
