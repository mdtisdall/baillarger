"""Work item 4 of docs/plans/patch-outside-in.md: diagnostics of D3's fixed
point, on a start field's columns. They change no model value and write no
τ field.

    patch_d3_diag.py MODE BOX_DIR SURFACE_DIR START_DIR REF_DIR OUT_DIR FIG_DIR

REF_DIR: the D3 run on the same columns (patch_d3.py, gradient shifts), with
horizons.npz and shifts.npz. OUT_DIR: the diagnostic's directory.

MODE:
- identity: the features resampled at the identity (q = u, every sample on a
  grid point: patch_d3_lib.resample_features gives the features back, and a
  sample is valid where it was), then the shifts and the fit as REF. r must
  equal REF's r to rounding (not 0: the fit on unchanged features is the
  first fit). Reported: the valid samples against REF's, max |r − r_REF|.
- outer: REF's shifts (shifts.npz), the fit continued to OUTER outer
  iterations: flattening.fit with n_outer = 1, called OUTER times, each from
  the r of the call before (fit_warp's own outer loop is the same: each outer
  iteration re-reads the shifts where the current horizons are and solves from
  the current r). Per iteration: CG iterations, weighted rms, and the change of
  r, |r_k − r_{k−1}| (p50, p95, max). The first four reproduce REF's r
  (reported).
- passes: PASSES passes from REF. Pass 1 is REF. Pass k + 1: the features
  resampled at the composed horizons Z_k, the shifts again (flatten.shifts by
  flattening.pair_shifts, the same settings), the fit (the same settings), and
  the composition.
  - Z_k is a map from a level t to the start coordinate u, kept on the
    levels λ_j = 0.08 j. Z_1 = REF's z.
  - Resampling: Z_k is interpolated linearly in t at the samples' steps
    (0.04), with no value past the last level; the features at u = Z_k(t),
    linear in u, valid where both bracketing samples are valid (where u falls
    on a sample, that sample alone: patch_d3_lib.resample_features).
  - The fit on the resampled features gives the increment r_k on the levels:
    level λ is at t = λ + r_k(λ) in the resampled coordinate.
  - Composition: Z_{k+1}(λ) = Z_k(λ + r_k(λ)), Z_k interpolated linearly in t
    (np.interp on the level grid), as a function of t: no inversion, so a
    reversal of Z_k is carried as it is and is not made monotone. Where λ +
    r_k(λ) is below 0 or past the last level, the end value is used
    (np.interp's clamp); those samples are counted.
  - Per pass and level band: |r_k| p50 / p95; reversals of Z (columns, by
    level interval); 1 + dZ/dλ p1 / p50 / p99; valid samples; |Z_v − Z_w|
    over the mesh-edge pairs (p50, p90). Each pass's Z is kept
    (passes.npz).
- closure: on REF's columns and horizons, the shifts recomputed as REF
  computes them (flattening.pair_shifts on the pairs and on the pairs turned;
  checked equal to REF's shifts.npz), and no fit.
  - Triangle closure: every face of the surface mesh whose three vertices
    are columns, (a, b, c) in the face's order; at each level λ,
    c = s_ab + s_bc + s_ca, each read where its first column's horizon is
    (u = λ + r of that column), from the pair's own call or the turned call.
    |c| p50 / p90 / p99 by level band, beside |s| of those face edges in the
    same reads; and the same on the faces whose three reads all have a weight
    above the median weight (over the pairs' valid samples).
  - Shift against separation: |s_vw| p50 / p90 by level band and by the 3D
    distance (mm) between the two columns' points at their horizons (the path
    position at u = z, linear between the samples), bins SEP_BINS. The
    mesh-edge lengths at the surface (p5, p50, p95).
  - The column's own offset: r_v at the levels MAP_LEVELS as maps on the flat
    grid (0.16 mm, nearest column, no smoothing); the 0.5 mm tangential mean
    (the mean of r over the columns within TANGENT_MM on the flat map) and the
    SD of r minus it, beside the SD of the mean.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

import patch_d3_lib as DL
import patch_lib as PL
import patch_surface_lib as SL
from baillarger import flatten as FL
from baillarger import flattening as FG

OUTER = 12
PASSES = 6
SEP_BINS = (0.0, 0.08, 0.16, 0.24, np.inf)
MAP_LEVELS = (1.2, 2.0, 2.8)
TANGENT_MM = 0.5
BANDS = ((0.08, 0.8), (0.8, 1.6), (1.6, 2.4), (2.4, 3.2), (3.2, 4.0), (4.0, 4.48))


def log(s: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {s}", flush=True)


def pq(x: np.ndarray, q: list[float]) -> list[float] | None:
    x = x[np.isfinite(x)]
    return [round(float(v), 4) for v in np.percentile(x, q)] if x.size else None


def band_cols(tau: np.ndarray, a: float, b: float) -> np.ndarray:
    return np.flatnonzero((tau >= a - 1e-9) & (tau < b - 1e-9))


def fit(ps: FG.PairShifts, N: int, **kw: Any) -> FG.Warp:
    return FG.fit(ps, N, 0.0, DL.STEP, precond="line", **kw)


def pass_report(Z: np.ndarray, tau: np.ndarray, inc: np.ndarray | None, pairs: np.ndarray,
                valid_share: float) -> dict[str, Any]:
    g = np.diff(Z, axis=1) / DL.DTAU
    rev = g <= 0
    rep: dict[str, Any] = dict(
        ValidShare=round(valid_share, 4),
        ReversalColumns=int(rev.any(1).sum()),
        ReversalsByInterval={f"{tau[j]:.2f}": int(rev[:, j].sum()) for j in range(rev.shape[1]) if rev[:, j].any()},
        Stretch_p1_p50_p99=pq(g, [1, 50, 99]),
        Bands={})
    dz = np.abs(Z[pairs[:, 0]] - Z[pairs[:, 1]])
    for a, b in BANDS:
        j = band_cols(tau, a, b)
        rep["Bands"][f"{a:g}-{b:g}"] = dict(
            IncAbs_p50_p95=(pq(np.abs(inc[:, j]), [50, 95]) if inc is not None else None),
            Rough_p50_p90=pq(dz[:, j], [50, 90]))
    return rep


def resample_at(F: np.ndarray, M: np.ndarray, Z: np.ndarray, tau: np.ndarray, u: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray]:
    q = np.stack([np.interp(u, tau, Z[v], right=np.nan) for v in range(len(Z))])
    q = np.where(np.isfinite(q), q, -1.0)   # no value past the last level: out of range
    return DL.resample_features(F, M, q)


def section_figure(cols: DL.Columns, Zs: dict[str, np.ndarray], tau: np.ndarray, path: Path, title: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from patch_d3 import section_rows

    e3 = np.log(np.where(cols.valid, cols.echoes[..., 2], np.nan))
    secs = section_rows(cols.raw)
    fin = e3[np.isfinite(e3)]
    lo, hi = np.percentile(fin, [1, 99])
    fig, ax = plt.subplots(2, 1 + len(Zs), figsize=(5 * (1 + len(Zs)), 9), constrained_layout=True)
    for row, (name, cc) in enumerate(secs):
        c = cc[cc >= 0]
        a = ax[row, 0]
        a.imshow(e3[c].T, aspect="auto", cmap="gray", vmin=lo, vmax=hi,
                 extent=(-0.5, len(c) - 0.5, cols.u[-1] + DL.STEP / 2, cols.u[0] - DL.STEP / 2))
        a.set_title(f"before, {name}: log echo 3 against u", fontsize=9)
        for k, (lab, Z) in enumerate(Zs.items()):
            aft = FL.resample(e3[None], np.full(len(Z), cols.valid.shape[1]), Z, DL.STEP)[0]
            b = ax[row, k + 1]
            b.imshow(aft[c].T, aspect="auto", cmap="gray", vmin=lo, vmax=hi,
                     extent=(-0.5, len(c) - 0.5, tau[-1] + DL.DTAU / 2, tau[0] - DL.DTAU / 2))
            b.set_title(f"after {lab}, {name}: at the levels λ", fontsize=9)
    fig.suptitle(title, fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)
    return path


def closure(run: PL.Run, box: PL.PatchBox, s: SL.Surface, cols: DL.Columns, F: np.ndarray, M: np.ndarray,
            pairs: np.ndarray, r: np.ndarray, z: np.ndarray, tau: np.ndarray, ref_dir: Path, fig_dir: Path) -> None:
    import matplotlib
    from scipy.spatial import cKDTree

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    N = len(cols.vertex)
    ps = FG.pair_shifts(F, M, pairs, DL.STEP)
    pt = FG.pair_shifts(F, M, pairs[:, ::-1].copy(), DL.STEP)
    with np.load(ref_dir / "shifts.npz") as zs:
        same = bool(np.array_equal(zs["shift"], ps.shift) and np.array_equal(zs["turned_shift"], pt.shift))
    run.count(ShiftsEqualRef=same)
    log(f"shifts recomputed, equal to REF: {same}")
    S2 = np.concatenate([ps.shift, pt.shift]).astype(np.float64)
    W2 = np.concatenate([ps.weight, pt.weight]).astype(np.float64)
    key = np.concatenate([pairs[:, 0] * N + pairs[:, 1], pairs[:, 1] * N + pairs[:, 0]])
    order = np.argsort(key)
    wmed = float(np.median(ps.weight[M[pairs[:, 0]]]))

    def read(v: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = v * N + w
        i = order[np.searchsorted(key[order], k)]
        assert np.array_equal(key[i], k)
        q = (tau[None] + r[v]) / DL.STEP
        sv, ins = FL.interp_last(S2[i], q)
        wv, _ = FL.interp_last(W2[i], q)
        return np.where(ins, sv, np.nan), np.where(ins, wv, 0.0)

    col = -np.ones(len(s.V_mm), np.int64)
    col[cols.vertex] = np.arange(N)
    fc = col[s.F]
    fc = fc[(fc >= 0).all(1)]
    sab, wab = read(fc[:, 0], fc[:, 1])
    sbc, wbc = read(fc[:, 1], fc[:, 2])
    sca, wca = read(fc[:, 2], fc[:, 0])
    c = sab + sbc + sca
    strong = (wab > wmed) & (wbc > wmed) & (wca > wmed)
    sall = np.abs(np.concatenate([sab, sbc, sca]))
    cl = {}
    for a, b in BANDS:
        j = band_cols(tau, a, b)
        cj = np.abs(c[:, j])
        st = strong[:, j]
        cl[f"{a:g}-{b:g}"] = dict(
            AbsC_p50_p90_p99=pq(cj, [50, 90, 99]), AbsS_p50_p90_p99=pq(sall[:, j], [50, 90, 99]),
            Strong_n=int(st.sum()), StrongAbsC_p50_p90_p99=pq(cj[st], [50, 90, 99]),
            StrongAbsS_p50_p90_p99=pq(np.abs(np.concatenate([sab[:, j][st], sbc[:, j][st], sca[:, j][st]])),
                                      [50, 90, 99]))
    run.count(Faces=int(len(fc)), WeightMedian=round(wmed, 4), Closure=cl)

    A = box.affine[:3, :3]
    n = cols.valid.shape[1]
    xyz = cols.xyz

    def point(v: np.ndarray, j: int) -> np.ndarray:
        q = z[v, j] / DL.STEP
        i0 = np.clip(np.floor(q).astype(np.int64), 0, n - 2)
        w = (q - i0)[:, None]
        p = (1 - w) * xyz[v, i0] + w * xyz[v, i0 + 1]
        p[(q < 0) | (q > n - 1)] = np.nan
        out: np.ndarray = p @ A.T
        return out

    sp, _ = read(pairs[:, 0], pairs[:, 1])
    sep: dict[str, Any] = {}
    for a, b in BANDS:
        d_l, s_l = [], []
        for j in band_cols(tau, a, b):
            d_l.append(np.linalg.norm(point(pairs[:, 0], j) - point(pairs[:, 1], j), axis=1))
            s_l.append(np.abs(sp[:, j]))
        dd, ss = np.concatenate(d_l), np.concatenate(s_l)
        row = {}
        for lo, hi in zip(SEP_BINS[:-1], SEP_BINS[1:]):
            m = (dd >= lo) & (dd < hi)
            row[f"{lo:g}-{hi:g}"] = dict(n=int(m.sum()), AbsS_p50_p90=pq(ss[m], [50, 90]))
        sep[f"{a:g}-{b:g}"] = row
    el = np.linalg.norm(s.V_mm[cols.vertex[pairs[:, 0]]] - s.V_mm[cols.vertex[pairs[:, 1]]], axis=1)
    run.count(Separation=sep, MeshEdgeMM_p5_p50_p95=pq(el, [5, 50, 95]))
    dr = np.abs(r[pairs[:, 0]] - r[pairs[:, 1]])
    run.count(RoughnessR={f"{a:g}-{b:g}": pq(dr[:, band_cols(tau, a, b)], [50, 90]) for a, b in BANDS})

    nb = cKDTree(cols.uv).query_ball_point(cols.uv, TANGENT_MM)
    offs: dict[str, Any] = {}
    gu, gv, gc = cols.raw["grid_u"], cols.raw["grid_v"], cols.raw["grid_col"]
    fig, ax = plt.subplots(1, len(MAP_LEVELS), figsize=(6 * len(MAP_LEVELS), 5.5), constrained_layout=True)
    for k, lv in enumerate(MAP_LEVELS):
        j = int(round(lv / DL.DTAU))
        rv = r[:, j]
        mean = np.array([rv[i].mean() for i in nb])
        offs[f"{lv:g}"] = dict(SD_r=round(float(rv.std()), 4), SD_mean05=round(float(mean.std()), 4),
                               SD_r_minus_mean05=round(float((rv - mean).std()), 4),
                               AbsRMinusMean_p50_p90=pq(np.abs(rv - mean), [50, 90]))
        img = np.where(gc >= 0, rv[np.maximum(gc, 0)], np.nan)
        lim = np.nanpercentile(np.abs(img), 99)
        im = ax[k].imshow(img.T, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim,
                          extent=(gu[0] - 0.08, gu[-1] + 0.08, gv[0] - 0.08, gv[-1] + 0.08))
        ax[k].set_title(f"r_v at λ = {lv:g} (flat grid 0.16 mm, nearest column, no smoothing)", fontsize=9)
        ax[k].set_xlabel("flat u (mm)")
        ax[k].set_ylabel("flat v (mm)")
        fig.colorbar(im, ax=ax[k], shrink=0.8)
    p = fig_dir / f"d3-r-maps-{ref_dir.name}.png"
    fig.savefig(p, dpi=80)
    plt.close(fig)
    run.count(Offsets=offs, Figure=str(p))
    log(f"closure: {json.dumps(cl)}")


def main(argv: list[str]) -> None:
    if len(argv) != 7:
        raise SystemExit(__doc__)
    mode = argv[0]
    box_dir, surf_dir, start_dir, ref_dir, out_dir, fig_dir = (Path(a) for a in argv[1:])
    t0 = time.time()
    run = PL.Run(out_dir, dict(Mode=mode, Ref=str(ref_dir), Outer=OUTER, Passes=PASSES,
                               Estimator="flatten.shifts (flattening.pair_shifts), first values",
                               Fit="flattening.fit, line preconditioner, first values"))
    box = PL.load_box(box_dir)
    s = SL.read_surface(surf_dir, box)
    ref_set = json.loads((ref_dir / "run.json").read_text())["Settings"]
    cols = DL.load_columns(start_dir, suffix=ref_set.get("ColumnsSuffix", ""))
    N = len(cols.vertex)
    F, _ = DL.features(cols.echoes, cols.valid)
    M = cols.valid
    rho = float(ref_set.get("Rho", 0.0))
    run.setting(Rho=rho, ColumnsSuffix=ref_set.get("ColumnsSuffix", ""),
                RhoNote="REF's disc mean of the features (patch_d3_lib.disc_mean), applied as REF does; in passes "
                        "after each resampling")
    F_raw = F
    if rho > 0:
        F, _ = DL.disc_mean(F, M, cols.uv, rho)
    pairs = DL.pairs_from_mesh(s.F, cols.vertex)
    with np.load(ref_dir / "horizons.npz") as h:
        r_ref, z_ref, tau = h["r"], h["z"], h["tau"]
    if mode == "identity":
        Fi, Mi = DL.resample_features(F, M, np.broadcast_to(cols.u, M.shape))
        ps = FG.pair_shifts(Fi, Mi, pairs, DL.STEP)
        wp = fit(ps, N)
        d = np.abs(wp.r - r_ref)
        run.count(FeaturesMaxAbsDiff=float(np.abs(Fi - F)[:, M].max()), ValidSame=bool(np.array_equal(Mi, M)),
                  ValidRef=int(M.sum()), ValidIdentity=int(Mi.sum()), MaxAbsRMinusRef=float(d.max()),
                  AbsRMinusRef_p50_p99=pq(d, [50, 99]))
        log(f"identity: valid same {np.array_equal(Mi, M)}, max |r − r_ref| {d.max():.3g}")
    elif mode == "outer":
        with np.load(ref_dir / "shifts.npz") as zs:
            ps = FG.PairShifts(zs["pairs"], zs["shift"], zs["weight"], float(zs["energy_ref"]))
        r = np.zeros((N, len(tau)))
        rows = []
        mu = ref_set.get("Mu")
        run.setting(Mu=mu, FitPrecond=ref_set.get("FitPrecond", "line"), FitOfREF=("patch_d3_lib.fit_smooth" if mu is not None else "flattening.fit"))
        L = DL.laplacian_rows(pairs, N)[0] if mu is not None else None
        for k in range(OUTER):
            if mu is None:
                wp = fit(ps, N, r0=r, n_outer=1)
                r_new, info0 = wp.r, wp.info[0]
            else:
                _, r_new, inf = DL.fit_smooth(ps.pairs, ps.shift, ps.weight, N, float(mu), L, n_outer=1, r0=r,
                                              precond=ref_set.get("FitPrecond", "line"))
                info0 = inf[0]
            dr = np.abs(r_new - r)
            info = dict(info0, outer=k, dR_p50_p95_max=[round(float(x), 5) for x in
                                                              (np.median(dr), np.percentile(dr, 95), dr.max())])
            if k == 3:
                info["MaxAbsMinusRef"] = float(np.abs(r_new - r_ref).max())
            rows.append(info)
            log(f"outer {k}: cg {info['cg_iters']}, rms {info['weighted_rms_mm']:.5f}, |Δr| p50/p95/max "
                f"{info['dR_p50_p95_max']}")
            r = r_new
        run.count(Iterations=rows, RFinalMinusRef=DL.spread(r - r_ref))
        np.savez_compressed(out_dir / "horizons.npz", tau=tau, r=r, z=tau[None] + r)
    elif mode == "passes":
        Z = z_ref.copy()
        Zs = [Z.copy()]
        reps = [pass_report(Z, tau, r_ref, pairs, float(M.mean()))]
        log(f"pass 1 (REF): {json.dumps(reps[0]['Bands'])}")
        for k in range(2, PASSES + 1):
            Fk, Mk = resample_at(F_raw, M, Z, tau, cols.u)
            if rho > 0:
                Fk, _ = DL.disc_mean(Fk, Mk, cols.uv, rho)
            ps = FG.pair_shifts(Fk, Mk, pairs, DL.STEP)
            wp = fit(ps, N)
            t = tau[None] + wp.r
            clamp = int(((t < 0) | (t > tau[-1])).sum())
            Z = np.stack([np.interp(t[v], tau, Z[v]) for v in range(N)])
            Zs.append(Z.copy())
            rp = pass_report(Z, tau, wp.r, pairs, float(Mk.mean()))
            rp.update(FitInfo=wp.info, ClampedSamples=clamp)
            reps.append(rp)
            log(f"pass {k}: valid {Mk.mean():.4f}, reversal columns {rp['ReversalColumns']}, "
                f"{json.dumps(rp['Bands'])}")
        run.count(Passes=reps)
        np.savez_compressed(out_dir / "passes.npz", tau=tau, Z=np.stack(Zs), vertex=cols.vertex)
        fig = section_figure(cols, {"pass 1": Zs[0], "pass 3": Zs[2], f"pass {PASSES}": Zs[-1]}, tau,
                             fig_dir / f"d3-passes-{ref_dir.name}-{box_dir.name}.png",
                             f"{ref_dir.name}: repeated passes, echo 3 sections, same grey range")
        run.count(Figure=str(fig))
    elif mode == "closure":
        closure(run, box, s, cols, F, M, pairs, r_ref, z_ref, tau, ref_dir, fig_dir)
    else:
        raise SystemExit(f"unknown mode {mode}")
    run.count(Seconds=round(time.time() - t0, 2))
    run.done()


if __name__ == "__main__":
    main(sys.argv[1:])
