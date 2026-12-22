"""Work item 4 of docs/plans/patch-outside-in.md: one D3 run (the section
"D3: alignment of the profiles in the unfolded volume").

    patch_d3.py BOX_DIR SURFACE_DIR START_DIR OUT_DIR FIG_DIR
        [--estimator grad|dyn] [--echoes 1,2] [--leave-out FRACTION]
        [--check known-warp|fixed-point --ref REF_DIR]

BOX_DIR: item 1's crop set. SURFACE_DIR: item 2's surface (its mesh gives
the pairs). START_DIR: the start field, item-3/<S>/<box>/<cand>, with
tau.nii.gz and columns-end4.4/columns.npz (patch_columns.py --end-depth 4.4).
OUT_DIR: this run's directory (D3-D0, D3-D0-dyn, ...). FIG_DIR: the progress
figure d3-<name>-<box>.png.

- Samples, features, pairs, levels, the field: patch_d3_lib.
- Shifts: --estimator grad, flattening.pair_shifts (flatten.shifts and
  flatten.pair_weights with their first values: derivative scale 0.16, window
  0.32, shifts within ± 0.3; the energy reference the median over the valid
  samples of all pairs). --estimator dyn, flatten.dynamic_shifts (the same
  scales and bound, strain 0.2), in chunks of pairs; its weights by the same
  rule (flatten.pair_weights on its own correlation and energy, the energy
  reference the median over its valid samples): an assumption, see run.json.
  The pair turned (w, v) is called too: s_vw(u) + s_wv(u + s_vw(u)) at the
  samples with weight > 0 (0 for an exact estimator).
- The warp: flattening.fit (flatten.fit_warp) with s_lo = 0, the line
  preconditioner, its first values otherwise (levels every 0.08, ε = 0.2,
  four outer iterations, the anchor r_v(0) = 0). Horizons z = λ + r.
- Depth order: counted on z before anything is made monotone
  (patch_d3_lib.reversals).
- --leave-out F: a random F of the columns (seed LEAVE_OUT_SEED) is in no
  pair. Their r: the mean of their mesh neighbours' r, repeated until every
  left-out column has a value.
- --mu MU: the fit is patch_d3_lib.fit_smooth (a copy of fit_warp's loop
  with the smoothness block √μ (r_v − mean of r over v's mesh neighbours) at
  every level, for the columns with at least 3 neighbours among the columns).
  Without it, flattening.fit. --mu 0 runs the copy with no added block.
- --eps E (with --mu): the stiffness ε of the rows along the column.
- --feature-edge-limit D0_COLUMNS:EDGES_NPZ:MARGIN: a diagnostic only; the
  samples with u above the column's contrast edge (item 3's edge_depth,
  mapped by vertex) − MARGIN are made not valid before the shifts, so their
  rows get weight 0. Columns without an edge keep all their samples.
- --precond line|prior (with --mu): CG's preconditioner, fit_warp's line
  preconditioner or patch_d3_lib.PriorPreconditioner (with the data rows'
  mean diagonal per level), the system unchanged.
- --energy-ref median|noise, --noise NOISE_JSON: the weights' energy
  reference. median: as above. noise: the median of the noise-only energy
  (patch_d3_lib.noise_features and noise_energy_ref: white noise sampled
  along the columns, scaled as the features, flatten.shifts' energy read at
  the real shifts) over its valid samples. With --noise both references are
  computed and recorded, with the weights by level band under each. In a
  check (--check) the noise reference is REF's value, not recomputed.
- --leave-out-in-fit F: a random F of the columns (seed LEAVE_OUT_SEED) is
  in no pair's data rows (their pairs are not computed); they keep their
  smoothness and ε rows, so their r comes from the fit itself. No filling.
- The field: τ_D3 = −λ at each sample (λ from flatten.tau_of), δ = τ_D3 −
  τ_start spread to the voxels (patch_d3_lib.splat), τ_D3 = τ_start + δ where
  a voxel has weight, NaN elsewhere (counted).
- --check known-warp --ref REF: the features resampled at u + r*(u), with
  r*_v(u) = a(p_v) u / u_max, a(p) = KNOWN_AMP sin(2π p_x / (2 DISC_MM)) over
  the flat map (one period over the disc), u_max = the end (4.4); the fit on
  them; for each level λ_j of REF (the fit on the unwarped columns, same
  estimator and echoes), the image sample u = z_v(λ_j) is at u' with
  u' + r*(u') = u, and the spread over the columns of the warped fit's level
  at u' is reported (and, as a reference, the spread of u' itself, which is
  the level with no fit). No field is written.
- --check fixed-point --ref REF: the features resampled at REF's own horizons
  (z interpolated at the samples' steps), the fit on them; the distribution of
  that second r. No field is written.

Writes OUT_DIR/shifts.npz, horizons.npz, tau.nii.gz (not for the checks),
run.json, and the figure: the two sections of echo 3 through the centre of
the flat map (log echo 3, no trend) against u with the horizons every 0.4
drawn, and the same columns at their levels after the warp.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

import patch_d3_lib as DL
import patch_lib as PL
import patch_surface_lib as SL
import patch_tau_lib as TL
from baillarger import flatten as FL
from baillarger import flattening as FG

LEAVE_OUT_SEED = 20261220
KNOWN_AMP = 0.3
SMAX = 0.3
CHUNK = 2048


def log(s: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {s}", flush=True)


def dyn_pair_shifts(F: np.ndarray, M: np.ndarray, pairs: np.ndarray) -> FG.PairShifts:
    P, n = len(pairs), F.shape[2]
    S = np.zeros((P, n))
    NC = np.zeros((P, n))
    EN = np.zeros((P, n))
    VA = np.zeros((P, n), bool)
    for a in range(0, P, CHUNK):
        p = pairs[a:a + CHUNK]
        s, ncc, en, va = FL.dynamic_shifts(F[:, p[:, 0]], F[:, p[:, 1]], M[p[:, 0]], M[p[:, 1]], DL.STEP)
        S[a:a + CHUNK], NC[a:a + CHUNK], EN[a:a + CHUNK], VA[a:a + CHUNK] = s, ncc, en, va
    eref = float(np.median(EN[VA]))
    W = FL.pair_weights(NC, EN, VA, eref)
    return FG.PairShifts(pairs, S.astype(np.float32), W.astype(np.float32), eref)


def shifts_of(F: np.ndarray, M: np.ndarray, pairs: np.ndarray, est: str) -> FG.PairShifts:
    if est == "grad":
        return FG.pair_shifts(F, M, pairs, DL.STEP)
    return dyn_pair_shifts(F, M, pairs)


def turned_sum(ps: FG.PairShifts, pt: FG.PairShifts) -> np.ndarray:
    """s_vw(u) + s_wv(u + s_vw(u)) at the samples with weight > 0."""
    n = ps.shift.shape[1]
    q = np.arange(n)[None] + ps.shift / DL.STEP
    swv, ins = FL.interp_last(pt.shift.astype(np.float64), q)
    tot = ps.shift + swv
    return np.asarray(tot[(ps.weight > 0) & ins], np.float64)


def fill_left_out(r: np.ndarray, out: np.ndarray, all_pairs: np.ndarray) -> tuple[np.ndarray, int]:
    """r of the left-out columns: the mean of their mesh neighbours' r, repeated
    until every left-out column has a value. Returns (r, sweeps)."""
    N = r.shape[0]
    nb: list[list[int]] = [[] for _ in range(N)]
    for v, w in all_pairs:
        nb[v].append(w)
        nb[w].append(v)
    has = ~out
    r = r.copy()
    sweeps = 0
    todo = np.flatnonzero(out)
    while todo.size:
        sweeps += 1
        new = []
        for v in todo:
            k = [w for w in nb[v] if has[w]]
            if k:
                r[v] = r[k].mean(0)
                new.append(v)
        if not new:
            raise RuntimeError(f"{todo.size} left-out columns have no neighbour with a value")
        has[new] = True
        todo = np.flatnonzero(~has)
    return r, sweeps


def section_rows(z: dict[str, Any]) -> list[tuple[str, np.ndarray]]:
    """The columns of the two sections through the centre of the flat grid,
    ordered along the axis (grid_col of patch_columns.flat_grid)."""
    gu, gv, gc = z["grid_u"], z["grid_v"], z["grid_col"]
    i0 = int(np.argmin(np.abs(gu)))
    j0 = int(np.argmin(np.abs(gv)))
    return [("along u (v = 0)", np.asarray(gc[:, j0], np.int64)), ("along v (u = 0)", np.asarray(gc[i0, :], np.int64))]


def figure(cols: DL.Columns, z: np.ndarray, tau: np.ndarray, path: Path, title: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    e3 = np.log(np.where(cols.valid, cols.echoes[..., 2], np.nan))
    after = FL.resample(e3[None], np.full(len(z), cols.valid.shape[1]), z, DL.STEP)[0]
    secs = section_rows(cols.raw)
    fig, ax = plt.subplots(2, 3, figsize=(18, 9), constrained_layout=True)
    finite = e3[np.isfinite(e3)]
    lo, hi = np.percentile(finite, [1, 99])
    for row, (name, cc) in enumerate(secs):
        ok = cc >= 0
        x = np.flatnonzero(ok)
        c = cc[ok]
        a = ax[row, 0]
        a.imshow(e3[c].T, aspect="auto", cmap="gray", vmin=lo, vmax=hi,
                 extent=(-0.5, len(c) - 0.5, cols.u[-1] + DL.STEP / 2, cols.u[0] - DL.STEP / 2))
        for j in range(0, len(tau), 5):
            a.plot(np.arange(len(c)), z[c, j], lw=0.6, color="orange")
        a.set_title(f"before, {name}: log echo 3 against u, horizons every 0.4 (orange)", fontsize=9)
        a.set_ylabel("u = −τ start (a.u.; mm for D0)")
        a2 = ax[row, 1]
        a2.imshow(e3[c].T, aspect="auto", cmap="gray", vmin=lo, vmax=hi,
                  extent=(-0.5, len(c) - 0.5, cols.u[-1] + DL.STEP / 2, cols.u[0] - DL.STEP / 2))
        a2.set_ylim(a.get_ylim())
        a2.set_title(f"before, {name}: log echo 3 against u, nothing drawn", fontsize=9)
        a2.set_ylabel("u = −τ start (a.u.; mm for D0)")
        b = ax[row, 2]
        b.imshow(after[c].T, aspect="auto", cmap="gray", vmin=lo, vmax=hi,
                 extent=(-0.5, len(c) - 0.5, tau[-1] + DL.DTAU / 2, tau[0] - DL.DTAU / 2))
        b.set_title(f"after, {name}: log echo 3 at the levels λ", fontsize=9)
        b.set_ylabel("λ = −τ D3 (a.u.)")
        for q in (a, a2, b):
            q.set_xlabel(f"column along the section ({len(c)} columns, grid {0.16} mm)")
        _ = x
    fig.suptitle(title, fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path


def noise_features_of(cols: DL.Columns, sigma: np.ndarray, sds: list[float], shape: tuple[int, ...]
                      ) -> np.ndarray:
    return DL.noise_features(cols, sigma, sds, shape)


def weights_by_band(pairs: np.ndarray, M: np.ndarray, u: np.ndarray, Wa: np.ndarray, Wb: np.ndarray
                    ) -> dict[str, Any]:
    """The weights at the valid samples of each pair's first column, by band
    of u: p25 / p50 / p75 and the share of 0, under the two references."""
    from patch_d3_diag import BANDS

    out: dict[str, Any] = {}
    mv = M[pairs[:, 0]]
    for a, b in ((0.0, 0.08),) + BANDS:
        j = np.flatnonzero((u >= a - 1e-9) & (u < b - 1e-9))
        m = mv[:, j]
        rec = {}
        for nm, W in (("median", Wa), ("noise", Wb)):
            x = np.asarray(W[:, j], np.float64)[m]
            rec[nm] = dict(p25_p50_p75=[round(float(q), 4) for q in np.percentile(x, [25, 50, 75])],
                           ZeroShare=round(float((x <= 0).mean()), 4), n=int(x.size))
        out[f"{a:g}-{b:g}"] = rec
    return out


def known_warp_r(uv: np.ndarray, u: np.ndarray, u_max: float) -> np.ndarray:
    a = KNOWN_AMP * np.sin(2 * np.pi * uv[:, 0] / (2 * SL.DISC_MM))
    out: np.ndarray = a[:, None] * u[None] / u_max
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("box_dir", "surface_dir", "start_dir", "out_dir", "fig_dir"):
        ap.add_argument(a, type=Path)
    ap.add_argument("--estimator", choices=("grad", "dyn"), default="grad")
    ap.add_argument("--echoes", default="1,2", help="feature echoes, 1-based (echo 3 is refused)")
    ap.add_argument("--leave-out", type=float, default=0.0)
    ap.add_argument("--check", choices=("known-warp", "fixed-point"), default=None)
    ap.add_argument("--columns-suffix", default="", help="columns-end4.4<suffix> (e.g. -u0)")
    ap.add_argument("--rho", type=float, default=0.0,
                    help="disc mean of the features over the columns within rho mm on the flat map (diagnostic)")
    ap.add_argument("--ref", type=Path, default=None)
    ap.add_argument("--mu", type=float, default=None, help="smoothness weight (patch_d3_lib.fit_smooth)")
    ap.add_argument("--energy-ref", choices=("median", "noise"), default="median")
    ap.add_argument("--noise", type=Path, default=None, help="the orient noise file (thermal σ per echo)")
    ap.add_argument("--leave-out-in-fit", type=float, default=0.0)
    ap.add_argument("--eps", type=float, default=None, help="with --mu: the stiffness along the column (default 0.2)")
    ap.add_argument("--feature-edge-limit", default=None,
                    help="D0_COLUMNS:EDGES_NPZ:MARGIN — diagnostic only: samples with u > the column's contrast "
                         "edge − MARGIN are not valid for the shifts")
    ap.add_argument("--precond", choices=("line", "prior"), default="line",
                    help="with --mu: CG's preconditioner (patch_d3_lib.fit_smooth)")
    args = ap.parse_args()
    echoes = tuple(int(x) - 1 for x in args.echoes.split(","))
    if any(e not in (0, 1) for e in echoes):
        raise SystemExit("features are echoes 1 and 2 only")
    if args.energy_ref == "noise" and args.noise is None and not args.check:
        raise SystemExit("--energy-ref noise needs --noise")
    if args.leave_out and args.leave_out_in_fit:
        raise SystemExit("--leave-out and --leave-out-in-fit are exclusive")
    if args.check and args.ref is None:
        raise SystemExit("--check needs --ref")
    name = args.out_dir.name
    settings = dict(Estimator=args.estimator, FeatureEchoes1Based=[e + 1 for e in echoes], EndDepth=DL.END_DEPTH,
                    Step=DL.STEP, DTau=FG.DTAU, Eps=FG.EPS, Precond="line", SigD=0.16, SigW=0.32, SMax=SMAX,
                    Strain=(0.2 if args.estimator == "dyn" else None), LeaveOut=args.leave_out,
                    LeaveOutSeed=(LEAVE_OUT_SEED if args.leave_out else None), Check=args.check,
                    Ref=(str(args.ref) if args.ref else None), ColumnsSuffix=args.columns_suffix, Rho=args.rho,
                    Mu=args.mu, EnergyRefKind=args.energy_ref, Noise=(str(args.noise) if args.noise else None),
                    LeaveOutInFit=args.leave_out_in_fit, EpsAlongColumn=(args.eps if args.eps is not None else FG.EPS),
                    FeatureEdgeLimit=args.feature_edge_limit, FitPrecond=(args.precond if args.mu is not None else "line"),
                    MinNeighbours=(DL.MIN_NEIGHBOURS if args.mu is not None else None),
                    NoiseSeed=(DL.NOISE_SEED if args.noise else None),
                    Features="log echo / its SD over the valid samples; no trend; nothing set by a label",
                    Pairs="surface mesh edges with both ends columns, each once, smaller vertex index first")
    run = PL.Run(args.out_dir, settings)
    if args.estimator == "dyn":
        run.note("assumption: the dyn run's weights are flatten.pair_weights on dynamic_shifts' own correlation "
                 "and energy, energy reference the median over its own valid samples (the plan's 'the same "
                 "weights' read as the same rule)")
    box = PL.load_box(args.box_dir)
    s = SL.read_surface(args.surface_dir, box)
    cols = DL.load_columns(args.start_dir, suffix=args.columns_suffix)
    N, n = cols.valid.shape
    F, sds = DL.features(cols.echoes, cols.valid, echoes)
    F_sds = sds
    M = cols.valid
    pairs_all = DL.pairs_from_mesh(s.F, cols.vertex)
    run.count(Columns=N, Samples=n, ValidShare=round(float(M.mean()), 4), FeatureSD=sds,
              Pairs=int(len(pairs_all)), StartsMoved=int(cols.start_moved.sum()),
              ColumnsValidAtU0=int(M[:, 0].sum()))
    log(f"{name}: {N} columns, {n} samples, {len(pairs_all)} pairs")

    known = None
    if args.check == "known-warp":
        rstar = known_warp_r(cols.uv, cols.u, DL.END_DEPTH)
        F, M = DL.resample_features(F, M, cols.u[None] + rstar)
        known = rstar
        run.count(KnownWarpAmplitude=KNOWN_AMP, KnownWarp="a(p) = 0.3 sin(2π p_x / 10 mm), r* = a u / 4.4",
                  KnownWarpValidShare=round(float(M.mean()), 4))
    elif args.check == "fixed-point":
        with np.load(args.ref / "horizons.npz") as h:
            zr, tr = h["z"], h["tau"]
        q = np.stack([np.interp(cols.u, tr, zr[v], right=np.nan) for v in range(N)])
        F, M = DL.resample_features(F, M, np.nan_to_num(q, nan=-1.0))
        run.count(FixedPointValidShare=round(float(M.mean()), 4))
    if args.feature_edge_limit:
        d0c, edg, marg = args.feature_edge_limit.split(":")
        edge = DL.edge_depth_of(cols, Path(d0c), Path(edg))
        cut = np.isfinite(edge)
        lim = np.where(cut, edge - float(marg), np.inf)
        before = int(M.sum())
        M = M & (cols.u[None] <= lim[:, None])
        F = np.where(M[None], F, 0.0)
        run.count(FeatureEdgeLimitColumns=int(cut.sum()), FeatureEdgeLimitColumnsWithoutEdge=int((~cut).sum()),
                  ValidSamplesBefore=before, ValidSamplesAfter=int(M.sum()))
        run.note("feature edge limit: a diagnostic selector, not a term of D3; columns without an edge keep all "
                 "their samples")
    if args.rho > 0:
        # after the resampling of a check: the second pass's disc mean is on its own resampled features
        F, ratio = DL.disc_mean(F, M, cols.uv, args.rho)
        run.count(FeatureSDRatioAfterDiscMean=ratio)

    out = np.zeros(N, bool)
    pairs = pairs_all
    lo = args.leave_out or args.leave_out_in_fit
    if lo > 0:
        rng = np.random.default_rng(LEAVE_OUT_SEED)
        out[rng.choice(N, int(round(lo * N)), replace=False)] = True
        pairs = pairs_all[~out[pairs_all].any(1)]
        run.count(LeftOut=int(out.sum()), PairsKept=int(len(pairs)))

    t0 = time.time()
    eref = None
    if args.noise is not None:
        from baillarger.orient_noise import read_noise

        sigma = read_noise(args.noise).sigma
        ps_med = shifts_of(F, M, pairs, args.estimator)
        Fn = noise_features_of(cols, sigma, F_sds, box.shape)
        eref_n, EN_n, VA_n = DL.noise_energy_ref(Fn, M, pairs, ps_med.shift)
        run.count(ThermalSigma=[float(x) for x in sigma], EnergyRefMedian=ps_med.energy_ref,
                  EnergyRefNoise=eref_n, NoiseEnergy=DL.spread(EN_n[VA_n].astype(np.float64)),
                  NoiseFeatureSD=[round(float(np.std(Fn[i][M])), 5) for i in range(Fn.shape[0])])
        ps_noi = FG.pair_shifts(F, M, pairs, DL.STEP, energy_ref=eref_n)
        run.count(WeightsByBand=weights_by_band(pairs, M, cols.u, ps_med.weight, ps_noi.weight))
        log(f"energy references: median {ps_med.energy_ref:.6g}, noise {eref_n:.6g}")
        if args.energy_ref == "noise":
            eref = eref_n
    elif args.energy_ref == "noise":
        with np.load(args.ref / "shifts.npz") as zr_:
            eref = float(zr_["energy_ref"])
        run.note(f"noise energy reference taken from REF: {eref:.6g}")
    if eref is None:
        ps = shifts_of(F, M, pairs, args.estimator)
        pt = shifts_of(F, M, pairs[:, ::-1].copy(), args.estimator)
    else:
        ps = FG.pair_shifts(F, M, pairs, DL.STEP, energy_ref=eref)
        pt = FG.pair_shifts(F, M, pairs[:, ::-1].copy(), DL.STEP, energy_ref=eref)
    t_sh = time.time() - t0
    S, W = ps.shift.astype(np.float64), ps.weight.astype(np.float64)
    wpos = W > 0
    ts = turned_sum(ps, pt)
    run.count(ShiftSeconds=round(t_sh, 2), EnergyRef=ps.energy_ref,
              Shifts=DL.spread(S[wpos]), ShiftShareAtBound=round(float((np.abs(S[wpos]) >= SMAX - 1e-6).mean()), 4),
              Weights=DL.spread(W[M[pairs[:, 0]]]), WeightZeroShare=round(float((~wpos[M[pairs[:, 0]]]).mean()), 4),
              TurnedSum=DL.spread(ts), TurnedAbsP50P95=[round(float(x), 4) for x in np.percentile(np.abs(ts), [50, 95])])
    log(f"shifts {t_sh:.1f} s; |s_vw + s_wv| p50 {np.median(np.abs(ts)):.4f}")

    t0 = time.time()
    if args.mu is None:
        wp = FG.fit(ps, N, 0.0, DL.STEP, precond="line", log=log)
        r, tau, finfo = wp.r, wp.tau, wp.info
    else:
        L, nrows = DL.laplacian_rows(pairs_all, N)
        tau, r, finfo = DL.fit_smooth(ps.pairs, ps.shift, ps.weight, N, args.mu, L, log=log, precond=args.precond,
                                      eps=(args.eps if args.eps is not None else FG.EPS))
        run.count(SmoothnessRows=nrows)
    run.count(FitSeconds=round(time.time() - t0, 2), FitInfo=finfo, Levels=len(tau))
    if args.leave_out > 0:
        r, sweeps = fill_left_out(r, out, pairs_all)
        run.count(LeftOutFillSweeps=sweeps)
    z = tau[None] + r
    rv = np.diff(z, axis=1) <= 0
    no0 = ~cols.valid[:, 0]
    run.count(FirstSamples=DL.first_samples(cols, out if args.leave_out > 0 else None),
              Roughness=DL.roughness(pairs, r, tau, S, W),
              ReversalsFirstInterval=dict(Columns=int(rv[:, 0].sum()),
                                          OfThemNoValidSampleAtU0=int((rv[:, 0] & no0).sum()),
                                          OfThemValidAtU0=int((rv[:, 0] & ~no0).sum())))
    run.count(Reversals=DL.reversals(z), R=DL.spread(r[:, 1:]),
              RByLevel={f"{t:.2f}": DL.spread(r[:, j]) for j, t in enumerate(tau) if j % 5 == 0})
    np.savez_compressed(args.out_dir / "shifts.npz", pairs=pairs, shift=ps.shift, weight=ps.weight,
                        energy_ref=ps.energy_ref, turned_shift=pt.shift)
    np.savez_compressed(args.out_dir / "horizons.npz", tau=tau, r=r, z=z, vertex=cols.vertex, uv=cols.uv,
                        left_out=out, u=cols.u)

    if args.check == "known-warp":
        with np.load(args.ref / "horizons.npz") as h:
            z0, t0r = h["z"], h["tau"]
        assert np.allclose(t0r, tau)
        a = known[:, -1] / DL.END_DEPTH  # r* = a u / u_max → u' = u / (1 + a / u_max)
        rows = {}
        for j in range(1, len(tau)):
            uu = z0[:, j]
            up = uu / (1 + a)
            lam = np.array([np.interp(up[v], np.maximum.accumulate(z[v]), tau, right=np.nan)
                            if np.isfinite(up[v]) else np.nan for v in range(N)])
            rows[f"{tau[j]:.2f}"] = dict(Warped=DL.spread(lam), NoFit=DL.spread(up))
        run.count(KnownWarpSpreadByLevel=rows)
        sd = np.array([v["Warped"].get("SD", np.nan) for v in rows.values()])
        sd0 = np.array([v["NoFit"].get("SD", np.nan) for v in rows.values()])
        run.count(KnownWarpSD_median_over_levels=round(float(np.nanmedian(sd)), 4),
                  KnownWarpSD_NoFit_median_over_levels=round(float(np.nanmedian(sd0)), 4))
        log(f"known warp: median over levels of the SD of the warped fit's level {np.nanmedian(sd):.4f} "
            f"(no fit {np.nanmedian(sd0):.4f})")
    elif args.check == "fixed-point":
        run.count(SecondR=DL.spread(r[:, 1:]), SecondAbsR_p50_p95_p99=[
            round(float(x), 4) for x in np.percentile(np.abs(r[:, 1:]), [50, 95, 99])])
        log(f"fixed point: |r| p50/p95/p99 {np.percentile(np.abs(r[:, 1:]), [50, 95, 99])}")
    else:
        t0 = time.time()
        lev = DL.levels_of(z, tau, cols.u)
        delta = cols.u[None] - lev   # τ_D3 − τ_start = −λ − (−u)
        tstart = TL.read_field(args.start_dir, TL.TAU).astype(np.float64)
        dmean, wsum = DL.splat(cols.xyz, delta, box.shape)
        td3 = np.where(wsum > 0, tstart + dmean, np.nan)
        TL.write_field(args.out_dir, TL.TAU, td3, box)
        patch = PL.patch_mask(box)
        run.count(WriteSeconds=round(time.time() - t0, 2), SamplesWithLevel=int(np.isfinite(lev).sum()),
                  VoxelsWithValue=int((wsum > 0).sum()),
                  PatchVoxels=int(patch.sum()), PatchVoxelsWithValue=int((patch & (wsum > 0)).sum()),
                  PatchVoxelsWithout=int((patch & ~(wsum > 0)).sum()),
                  DeltaAtVoxels=DL.spread(dmean[wsum > 0]))
    fig = figure(cols, z, tau, args.fig_dir / f"d3-{name}-{args.box_dir.name}.png",
                 f"{name} ({args.box_dir.name}): sections of echo 3 through the centre, before and after the warp")
    run.count(Figure=str(fig))
    run.done()
    log(f"done {name}")


if __name__ == "__main__":
    main()
