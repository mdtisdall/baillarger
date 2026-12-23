"""Work item 7 of docs/plans/patch-outside-in.md: the checks of D5 (the
section's "Checks"), on the real patches. No phantom, no setting changed.

    patch_d5_checks.py identity   BOX SURF START TRACES OUT
    patch_d5_checks.py known-warp BOX SURF START TRACES OUT --base RUN
    patch_d5_checks.py loops      BOX TRACES OUT [--echoes 1,2]
    patch_d5_checks.py fixed      BOX SURF FIELD OUT
    patch_d5_checks.py noise      OUT NAME=BOTH:ECHO1:ECHO2 [NAME=...]

BOX: item 1's crop set. SURF: the outer surface S2c. START: the start field
(with columns/). TRACES: patch_d5.py's traces directory of that start (made
here if absent). FIELD: a τ field's directory (tau.nii.gz; a D5 field also has
delta.nii.gz). BOTH, ECHO1, ECHO2: patch_d5.py runs of one start.

- identity. Every trace is paired with itself and matched: s must be 0. Then
  the trace set and its copy (2N traces, the pairs (v, v + N)) are fitted with
  μ = 0: r must be 0.
- known-warp. A random half of the traces (seed HALF_SEED) has its features
  resampled at u + r*_v(u), r*_v(u) = a(p)(1 − u/u_max) + b(p) u/u_max, a =
  KNOWN_AMP sin(2π p_x / (2 DISC_MM)), b = KNOWN_AMP cos(2π p_y / (2 DISC_MM)),
  p the trace's flat position, u_max = 4.4: the top is moved by a(p). The other
  half keeps its features. The pairs are the fit's; the matches and the fit
  (μ = 0) are run again. The real profiles are not aligned, so the answer is
  known against the fit without the warp: the image sample that fit puts at
  level λ_j on trace v must get one level in the second fit, the same for all
  traces (the gauge). Error: that level minus λ_j, minus its median over the
  traces at λ_j. Beside it "no fit": the same with the sample's displacement
  in place of the level (what an unnoticed warp would leave). Counted at the
  samples valid in both. Recovered share, per level: 1 − the slope of the
  error on "no fit" over the warped traces. --base: patch_d5.py's run of this
  start with both echoes and μ = 0, the fit without the warp.
- loops. patch_d5_lib.loop_closure for every set of three traces whose three
  pairs are all in the fit: the distribution of the offset round the loop by
  the largest 3D distance of the loop's pairs and by depth u of the first
  trace, and a map on the flat position. Gates nothing.
- fixed. Traces sampled in FIELD (the same rule: a start at each patch voxel
  that FIELD's level 1.5 passes through) at u from −0.8 to 5.2, inside the
  surface only (φ ≥ 0), pairs by the same rule and seed, matched again. The
  offsets on the valid samples with weight > 0, by class of pair and by depth;
  an offset near 0 says that the field's levels already agree. Measured once;
  nothing is fitted. A D5 field is continued outside the surface by
  patch_d5_lib.continued_d5, any other by patch_columns.continued.
- noise. r of the fits with echo 1 alone and echo 2 alone, and with both, by
  band of λ: patch_compare.py's noise floor on D5's levels.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

import patch_columns as PC
import patch_d3_lib as DL
import patch_d5 as RUN
import patch_d5_lib as D5
import patch_lib as PL
import patch_surface_lib as SL
import patch_tau_lib as TL

KNOWN_AMP = 0.3
HALF_SEED = 20261224
DIST_BINS = (0.0, 0.3, 0.75, 1.5, 3.0, 6.0)
U_BINS = (-0.8, 0.0, 0.8, 1.6, 2.4, 3.2, 4.0, 5.21)
BANDS = ((-0.8, 0.08), (0.08, 0.8), (0.8, 1.6), (1.6, 2.4), (2.4, 3.2), (3.2, 4.0), (4.0, 5.21), (0.08, 4.0))


def absq(x: np.ndarray) -> dict[str, Any]:
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if not x.size:
        return dict(n=0)
    a = np.abs(x)
    return dict(n=int(x.size), median=round(float(np.median(x)), 4), SD=round(float(x.std()), 4),
                abs_p50_p75_p90_p95=[round(float(q), 4) for q in np.percentile(a, [50, 75, 90, 95])],
                share_above_0p16=round(float((a > 0.16).mean()), 4), share_above_0p32=round(float((a > 0.32).mean()), 4))


def by_bins(x: np.ndarray, at: np.ndarray, bins: tuple[float, ...]) -> dict[str, Any]:
    return {f"{a:g}-{b:g}": absq(x[(at >= a) & (at < b)]) for a, b in zip(bins[:-1], bins[1:], strict=True)}


def inputs(a: argparse.Namespace) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    box = PL.load_box(a.box)
    T = RUN.ensure_traces(box, a.surf, a.start, a.traces)
    tr = T["tr"]
    M = D5.valid_of(tr["echoes"], tr["xyz"])
    F, _ = DL.features(tr["echoes"].astype(np.float64), M)
    return tr, F, M, T["pairs"]["pairs"], T["pairs"]["cls"]


def identity(a: argparse.Namespace) -> None:
    run = PL.Run(a.out, dict(Check="identity", Mu=0.0))
    _, F, M, _, _ = inputs(a)
    N = len(M)
    self_pairs = np.stack([np.arange(N)] * 2, 1)
    m = D5.matches(F, M, self_pairs)
    S, W = m["shift"], m["weight"]
    run.count(Traces=N, MaxAbsShift_anySample=float(np.abs(S).max()), MaxAbsShift_weightedSamples=float(np.abs(S[W > 0]).max()),
              SamplesNonZero=int((S != 0).sum()), WeightedSamples=int((W > 0).sum()), Weights=DL.spread(W[W > 0]),
              NCC_onWeighted=DL.spread(m["ncc"][W > 0]))
    pairs = np.stack([np.arange(N), np.arange(N) + N], 1)
    _, r, info = D5.fit_d5(pairs, S, W, 2 * N, 0.0, pairs, log=RUN.log)
    run.count(FitMaxAbsR=float(np.abs(r).max()), FitInfo=info)
    run.done()
    RUN.log(f"identity: max |s| {np.abs(S).max():.6g}, max |r| {np.abs(r).max():.6g}")


def known_warp(uv: np.ndarray, u: np.ndarray) -> np.ndarray:
    k = 2 * np.pi / (2 * SL.DISC_MM)
    t = u[None] / D5.END_DEPTH
    out: np.ndarray = KNOWN_AMP * (np.sin(k * uv[:, :1]) * (1 - t) + np.cos(k * uv[:, 1:2]) * t)
    return out


def known(a: argparse.Namespace) -> None:
    run = PL.Run(a.out, dict(Check="known-warp", Mu=0.0, Amplitude=KNOWN_AMP, HalfSeed=HALF_SEED))
    tr, F, M, pairs, cls = inputs(a)
    N, u, uv = len(M), tr["u"], tr["uv"]
    half = np.zeros(N, bool)
    half[np.random.default_rng(HALF_SEED).permutation(N)[:N // 2]] = True
    rs = np.where(half[:, None], known_warp(uv, u), 0.0)
    F1, M1 = DL.resample_features(F, M, u[None] + rs)
    nb = pairs[cls == 0]
    with np.load(a.base / "horizons.npz") as h:                   # patch_d5.py's fit, both echoes, μ = 0
        lam, r0 = h["lam"], h["r"]
        if not np.array_equal(h["start"], tr["start"]):
            raise SystemExit(f"{a.base}: another set of traces")
    m1 = D5.matches(F1, M1, pairs, log=RUN.log)
    _, r1, info = D5.fit_d5(pairs, m1["shift"], m1["weight"], N, 0.0, nb, log=RUN.log)
    z0, z1 = lam[None] + r0, lam[None] + r1
    err = np.full((N, len(lam)), np.nan)
    nofit = np.full((N, len(lam)), np.nan)
    for v in range(N):
        q = z0[v]                                                 # the image sample of level λ_j
        up = np.interp(q, u + rs[v], u, left=np.nan, right=np.nan)   # where the warped trace holds it
        ok0 = np.interp(q, u, M[v].astype(float), left=0, right=0) > 0.999
        with np.errstate(invalid="ignore"):
            ok1 = np.interp(np.nan_to_num(up, nan=-1.0), u, M1[v].astype(float), left=0, right=0) > 0.999
        ok = ok0 & ok1 & np.isfinite(up)
        l1 = np.interp(np.nan_to_num(up), z1[v], lam, left=np.nan, right=np.nan)
        err[v, ok] = (l1 - lam)[ok]
        nofit[v, ok] = (up - q)[ok]
    gauge = np.full(len(lam), np.nan)
    some = np.isfinite(err).any(0)
    gauge[some] = np.nanmedian(err[:, some], 0)
    err -= gauge
    L = np.broadcast_to(lam, err.shape)
    rows = {}
    for lo, hi in BANDS:
        b = (L >= lo) & (L < hi)
        rows[f"{lo:g}-{hi:g}"] = dict(warped=absq(err[b & half[:, None]]), unwarped=absq(err[b & ~half[:, None]]),
                                      no_fit=absq(nofit[b & half[:, None]]))
    slopes = {}
    for j in range(len(lam)):
        g = np.isfinite(err[:, j]) & half
        if g.sum() > 100:
            slopes[f"{lam[j]:.2f}"] = round(1 - float(np.polyfit(nofit[g, j], err[g, j], 1)[0]), 4)
    run.count(Traces=N, Warped=int(half.sum()), RStar=DL.spread(rs[half]), ByBand=rows, FitInfo=info,
              GaugeByLevel={f"{t:.2f}": (None if not np.isfinite(g) else round(float(g), 4)) for t, g in zip(lam, gauge, strict=True)},
              RecoveredShareByLevel=slopes, RecoveredShare_median_0p08_4=round(float(np.median(
                  [v for k, v in slopes.items() if 0.08 <= float(k) < 4])), 4))
    np.savez_compressed(a.out / "known-warp.npz", lam=lam, half=half, uv=uv, err=err.astype(np.float32),
                        nofit=nofit.astype(np.float32))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    for x, lab, c in ((nofit[half], "no fit (the warp itself), warped half", "0.5"),
                      (err[half], "error, warped half", "C3"), (err[~half], "error, unwarped half", "C0")):
        p = np.full((3, len(lam)), np.nan)
        for j in range(len(lam)):
            f = np.abs(x[:, j][np.isfinite(x[:, j])])
            if f.size > 50:
                p[:, j] = np.percentile(f, [50, 90, 95])
        ax[0].plot(lam, p[0], color=c, label=lab)
        ax[0].plot(lam, p[1], color=c, ls=":")
    ax[0].set(xlabel="level λ of the fit without the warp", ylabel="|difference|, p50 (line), p90 (dotted)")
    ax[0].legend(fontsize=8)
    for q, lv in zip(ax[1:], (0.4, 2.0), strict=True):
        j = int(np.argmin(np.abs(lam - lv)))
        h = q.scatter(uv[half, 0], uv[half, 1], c=err[half, j], s=5, cmap="RdBu_r", vmin=-0.3, vmax=0.3)
        q.set(title=f"error at λ = {lam[j]:g}, warped half", xlabel="flat u, mm", ylabel="flat v, mm", aspect="equal")
    fig.colorbar(h, ax=ax[1:], label="level")
    fig.suptitle(f"{a.out.name}: a known warp of half of the traces (± {KNOWN_AMP}, tops moved), given back by the fit", fontsize=11)
    fig.savefig(a.out / "known-warp.png", dpi=80)
    run.done()
    RUN.log(f"known warp: {rows['0.08-4']}")


def loops(a: argparse.Namespace) -> None:
    run = PL.Run(a.out, dict(Check="loop closure", DistanceBins=DIST_BINS, DepthBins=U_BINS))
    tr, pp = np.load(a.traces / "traces.npz"), np.load(a.traces / "pairs.npz")
    tag = "e" + a.echoes.replace(",", "")
    mt = np.load(a.traces / f"matches-{tag}.npz")
    pairs, dist, cls = pp["pairs"], pp["dist"], pp["cls"]
    u, uv = tr["u"], tr["uv"]
    N = len(uv)
    tri = D5.triangles(pairs, N)
    off = D5.loop_closure(pairs, mt["shift"].astype(np.float64), mt["weight"].astype(np.float64), tri)
    key = {(int(x), int(y)): i for i, (x, y) in enumerate(pairs)}
    e = np.array([[key[(x, y)], key[(y, z)], key[(x, z)]] for x, y, z in tri])
    dmax = dist[e].max(1)
    nlong = (cls[e] > 0).sum(1)
    D = np.broadcast_to(dmax[:, None], off.shape)
    U = np.broadcast_to(u[None], off.shape)
    fin = np.isfinite(off)
    run.count(Loops=int(len(tri)), LoopsWithASample=int(fin.any(1).sum()), All=absq(off),
              LoopsByNumberOfRandomPairs={str(k): int((nlong == k).sum()) for k in range(4)},
              ByNumberOfRandomPairs={str(k): absq(off[nlong == k]) for k in range(4)},
              ByLargestDistance=by_bins(off, D, DIST_BINS), ByDepth=by_bins(off, U, U_BINS),
              ByDistanceAndDepth={f"{x:g}-{y:g}": by_bins(off[(dmax >= x) & (dmax < y)], U[(dmax >= x) & (dmax < y)], U_BINS)
                                  for x, y in zip(DIST_BINS[:-1], DIST_BINS[1:], strict=True)})
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bands = ((0.08, 0.8), (0.8, 1.6), (1.6, 2.4), (2.4, 3.2), (3.2, 4.4))
    fig, ax = plt.subplots(2, len(bands), figsize=(4.4 * len(bands), 8.6), constrained_layout=True)
    near = dmax < 0.5
    M = np.full((2, len(bands), N), np.nan)
    for row, sel in enumerate((near, ~near)):
        for k, (lo, hi) in enumerate(bands):
            x = np.abs(off[sel][:, (u >= lo) & (u < hi)])
            c = np.isfinite(x).sum(1)
            mean = np.where(c > 0, np.nansum(x, 1) / np.maximum(c, 1), np.nan)
            ids = tri[sel].ravel()
            val = np.repeat(mean, 3)
            g = np.isfinite(val)
            cnt = np.bincount(ids[g], minlength=N)
            M[row, k] = np.where(cnt > 0, np.bincount(ids[g], val[g], minlength=N) / np.maximum(cnt, 1), np.nan)
            q = ax[row, k]
            h = q.scatter(uv[:, 0], uv[:, 1], c=M[row, k], s=4, cmap="viridis", vmin=0, vmax=0.4)
            q.set(aspect="equal", title=f"u {lo:g}–{hi:g}, largest distance {'<' if row == 0 else '≥'} 0.5 mm")
            q.title.set_fontsize(9)
    fig.colorbar(h, ax=ax, label="mean |offset round the loop|, per trace over its loops", shrink=0.7)
    fig.suptitle(f"{a.out.name}: loop closure of the matches on the flat map", fontsize=12)
    fig.savefig(a.out / "loops.png", dpi=75)
    np.savez_compressed(a.out / "loops.npz", tri=tri, offset=off.astype(np.float32), dmax=dmax, map=M, uv=uv, u=u)
    run.done()
    RUN.log(f"loops: {len(tri):,}, {absq(off)}")


def fixed(a: argparse.Namespace) -> None:
    run = PL.Run(a.out, dict(Check="fixed point", Field=str(a.field)))
    box = PL.load_box(a.box)
    surf = TL.load_surface(a.surf, box)
    tau = TL.read_field(a.field).astype(np.float64)
    d5 = (a.field / D5.DELTA).exists()
    fc = D5.continued_d5(tau, TL.read_field(a.field, D5.DELTA).astype(np.float64), surf) if d5 else PC.continued("tau", tau, surf)
    grad = PC.voxel_gradient(fc)
    x0 = D5.start_voxels(fc, grad, PL.patch_mask(box)).astype(np.float64)
    u = np.round(np.arange(D5.LAM_LO, D5.LAM_HI + D5.STEP / 2, D5.STEP), 6)
    tr = D5.traces_from_starts(box, surf, fc, grad, x0, u, D5.LAM_HI, -D5.LAM_LO)
    M = D5.valid_of(tr["echoes"], tr["xyz"])
    with np.errstate(invalid="ignore"):
        M &= PC.trilinear([surf.phi.astype(np.float64)], np.nan_to_num(tr["xyz"].reshape(-1, 3).astype(np.float64))
                          )[0].reshape(M.shape) >= 0
    F, _ = DL.features(tr["echoes"].astype(np.float64), M)
    P, C, dist, counts = D5.pairs_by_distance(x0 * box.vox, x0)
    m = D5.matches(F, M, P, log=RUN.log)
    S, W = m["shift"].astype(np.float64), m["weight"]
    s = np.where(W > 0, S, np.nan)
    U = np.broadcast_to(u[None], S.shape)
    w = np.where(W > 0, W, 0).astype(np.float64)
    run.count(D5Field=d5, Traces=int(len(x0)), Pairs=counts, All=absq(s), WeightedRms=round(float(np.sqrt((w * S**2).sum() / w.sum())), 4),
              ByClass={str(c): absq(s[C == c]) for c in np.unique(C)},
              WeightedRmsByClass={str(c): round(float(np.sqrt((w[C == c] * S[C == c]**2).sum() / w[C == c].sum())), 4)
                                  for c in np.unique(C)},
              ByDepth=by_bins(s, U, U_BINS), ShareAtBound=round(float((np.abs(s[np.isfinite(s)]) >= D5.SMAX - 1e-6).mean()), 4),
              Weights=DL.spread(W[W > 0]))
    np.savez_compressed(a.out / "fixed.npz", start=x0, u=u, pairs=P, cls=C, dist=dist, shift=m["shift"], weight=W)
    run.done()
    RUN.log(f"fixed point {a.field.name}: {absq(s)}")


def noise(a: argparse.Namespace) -> None:
    run = PL.Run(a.out, dict(Check="noise floor"))
    for spec in a.runs:
        name, rest = spec.split("=", 1)
        r = {}
        ref: Any = None
        for k, p in zip(("both", "echo1", "echo2"), rest.split(":"), strict=True):
            with np.load(Path(p) / "horizons.npz") as z:
                r[k] = z["r"].astype(np.float64)
                if ref is not None and not np.array_equal(ref[1], z["start"]):
                    raise SystemExit(f"{p}: another set of traces")
                ref = (z["lam"], z["start"])
        out: dict[str, Any] = {}
        for lo, hi in BANDS:
            j = (ref[0] >= lo - 1e-9) & (ref[0] < hi - 1e-9)
            b, x, y = (v[:, j] - v[:, j].mean(0) for v in (r["both"], r["echo1"], r["echo2"]))
            out[f"{lo:g}-{hi:g}"] = dict(
                SD_both=b.std(), SD_echo1=x.std(), SD_echo2=y.std(), SD_diff=(x - y).std(), SD_diff_over_sqrt2=(x - y).std() / np.sqrt(2),
                corr_1_2=np.corrcoef(x.ravel(), y.ravel())[0, 1], corr_1_both=np.corrcoef(x.ravel(), b.ravel())[0, 1],
                corr_2_both=np.corrcoef(y.ravel(), b.ravel())[0, 1], Repeats=2 * (x * y).mean() / (x.var() + y.var()))
            out[f"{lo:g}-{hi:g}"] = {k: round(float(v), 4) for k, v in out[f"{lo:g}-{hi:g}"].items()}
        run.count(**{name: out})
        RUN.log(f"{name}: {out['0.08-4']}")
    run.done()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="check", required=True)
    for name, args in (("identity", ("box", "surf", "start", "traces", "out")), ("known-warp", ("box", "surf", "start", "traces", "out")),
                       ("loops", ("box", "traces", "out")), ("fixed", ("box", "surf", "field", "out")), ("noise", ("out",))):
        p = sub.add_parser(name)
        for x in args:
            p.add_argument(x, type=Path)
        if name == "known-warp":
            p.add_argument("--base", type=Path, required=True)
        if name == "loops":
            p.add_argument("--echoes", default="1,2")
        if name == "noise":
            p.add_argument("runs", nargs="+")
    a = ap.parse_args()
    {"identity": identity, "known-warp": known, "loops": loops, "fixed": fixed, "noise": noise}[a.check](a)


if __name__ == "__main__":
    main()
