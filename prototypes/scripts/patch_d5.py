"""Work item 7 of docs/plans/patch-outside-in.md: one D5 run (the section
"D5: whole profiles matched over a range of distances").

    patch_d5.py BOX_DIR SURFACE_DIR START_DIR TRACES_DIR OUT_DIR
        [--mu MU] [--echoes 1,2]

BOX_DIR: item 1's crop set (patch.nii.gz beside it). SURFACE_DIR: item 2's
surface S2c (the outer surface; its field continues τ outside for the
tracer). START_DIR: the start field (tau.nii.gz) with item 3's columns
(columns/columns.npz: the disc's columns, used only for each trace's flat-map
position and for the map of τ at the outer surface). TRACES_DIR: the traces of
this start field and their pairs (made here if absent: traces.npz, pairs.npz,
traces.json) and the matches per echo set (matches-e<echoes>.npz: measured
once, shared by the runs of μ = 0 and μ = 10). OUT_DIR: this run.

Steps (patch_d5_lib, whose docstring has every rule):
- traces from the level u = 1.5 of the start field, both ways; features
  (log echo / its SD over the valid samples, the echoes given; echo 3 is
  refused); pairs (neighbours and two random per distance 0.5, 1, 2, 4 mm);
- the matches (dynamic warping of the derivative signals, |s| ≤ 0.8,
  |ds/du| ≤ 0.25, free ends) and the per-sample weights;
- the fit: no anchor, ε = 0.2, μ (0 or 10), five passes, the gauge, the
  reversals counted before z is made to rise;
- the field: λ of every sample (no clamping at the top), τ_D5 = −λ, δ =
  τ_D5 − τ_start written back by patch_d3_lib.writeback2 (σ = 1 voxel) on Ω
  (the voxels where τ_start is finite); τ_D5 = τ_start + δ on Ω.

Writes OUT_DIR/horizons.npz, tau.nii.gz, delta.nii.gz (δ on Ω, which the
continuation outside the surface needs), run.json, and figures in OUT_DIR:
sections.png (log echo 3 of the traces along the flat map's u axis, before
with the horizons every 0.4, and after at the levels) and tau-top.png (τ_D5
at the outer surface on the flat map: the disc columns' start points,
trilinear in the field continued outside the surface by patch_d5_lib.
continued_d5; the tissue voxels of the patch with τ_D5 > 0 as points at the
nearest disc column). Positive τ in tissue is neither shifted nor clipped.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from scipy.spatial import cKDTree

import patch_columns as PC
import patch_d3_lib as DL
import patch_d5_lib as D5
import patch_lib as PL
import patch_tau_lib as TL


def log(s: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {s}", flush=True)


def ensure_traces(box: PL.PatchBox, surf_dir: Path, start_dir: Path, tdir: Path) -> dict[str, Any]:
    """traces.npz and pairs.npz of TRACES_DIR, made if absent."""
    tp, pp = tdir / "traces.npz", tdir / "pairs.npz"
    if not tp.exists() or not pp.exists():
        t0 = time.time()
        tdir.mkdir(parents=True, exist_ok=True)
        surf = TL.load_surface(surf_dir, box)
        tau = TL.read_field(start_dir).astype(np.float64)
        tr = D5.traces_from_level(box, surf, tau, PL.patch_mask(box))
        cols = dict(np.load(start_dir / "columns" / "columns.npz"))
        uv, dvox = D5.flat_position(tr["start"], cols)
        start_mm = tr["start"] * box.vox
        P, C, dist, counts = D5.pairs_by_distance(start_mm, tr["start"])
        np.savez_compressed(tp, uv=uv, uv_distance_vox=dvox, **tr)
        np.savez_compressed(pp, pairs=P, cls=C, dist=dist)
        V = D5.valid_of(tr["echoes"], tr["xyz"])
        area = D5.bundle_area(tr["xyz"].astype(np.float64), tr["u"], P[C == 0], np.asarray(box.vox, np.float64))
        rec = dict(Start=str(start_dir), Surface=str(surf_dir), Box=str(box.root), Level=D5.START_LEVEL,
                   EndDepth=D5.END_DEPTH, Traces=int(len(V)), ValidShare=round(float(V.mean()), 4),
                   ValidAtU0=int(V[:, 0].sum()), ReachedSurface=int(tr["reached_surface"].sum()),
                   StopInward={k: int((tr["stop_in"] == i).sum()) for i, k in enumerate(tr["stop_reasons"])},
                   StopOutward={k: int((tr["stop_out"] == i).sum()) for i, k in enumerate(tr["stop_reasons"])},
                   TopU=DL.spread(tr["top_u"]), BottomU=DL.spread(tr["bottom_u"]),
                   FlatPositionDistanceVox=DL.spread(dvox), Pairs=counts,
                   PairDistanceByClass={str(c): DL.spread(dist[C == c]) for c in np.unique(C)},
                   BundleAreaOverStartLevel={f"{u:.2f}": dict(DL.spread(area[:, k]), ShareBelowTenth=round(float(
                       (area[:, k][np.isfinite(area[:, k])] < 0.1).mean()), 4) if np.isfinite(area[:, k]).any() else None)
                       for k, u in enumerate(tr["u"]) if k % 10 == 0},
                   Components=int(len(np.unique(D5.components(P, len(V))))),
                   Seconds=round(time.time() - t0, 1))
        (tdir / "traces.json").write_text(json.dumps(rec, indent=1, default=PL._json))
        log(f"traces: {rec['Traces']}, pairs {counts['Pairs']}, {rec['Seconds']} s")
    return dict(tr=dict(np.load(tp)), pairs=dict(np.load(pp)))


def ensure_matches(tdir: Path, F: np.ndarray, M: np.ndarray, pairs: np.ndarray, tag: str) -> dict[str, Any]:
    mp = tdir / f"matches-{tag}.npz"
    if not mp.exists():
        t0 = time.time()
        m = D5.matches(F, M, pairs, log=log)
        m["seconds"] = np.float64(time.time() - t0)
        np.savez_compressed(mp, **m)
        log(f"matches {tag}: {time.time() - t0:.1f} s")
    return dict(np.load(mp))


def tau_top_figure(fc: np.ndarray, pos: np.ndarray, cols: dict[str, Any], path: Path, title: str) -> dict[str, Any]:
    """fc: the continued field; pos: the patch's tissue voxels with τ > 0."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p0 = np.asarray(cols["path"], np.float64)[:, 0]
    ok = np.isfinite(p0).all(1)
    t = np.full(len(p0), np.nan)
    t[ok] = PC.trilinear([fc], p0[ok])[0]
    uv = np.asarray(cols["uv"], np.float64)
    puv = uv[ok][cKDTree(p0[ok]).query(np.argwhere(pos))[1]] if pos.any() else np.zeros((0, 2))
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    fin = np.isfinite(t)
    lim = float(np.nanpercentile(np.abs(t), 99)) if fin.any() else 1.0
    sc = ax[0].scatter(uv[fin, 0], uv[fin, 1], c=t[fin], s=3, cmap="RdBu_r", vmin=-lim, vmax=lim)
    plt.colorbar(sc, ax=ax[0], label="τ at the outer surface")
    ax[0].plot(puv[:, 0], puv[:, 1], ".", color="k", ms=1.5, label=f"tissue voxels with τ > 0 ({len(puv)})")
    ax[0].legend(loc="lower right", fontsize=7)
    ax[0].set_aspect("equal")
    ax[0].set_xlabel("flat u, mm")
    ax[0].set_ylabel("flat v, mm")
    ax[0].set_title("τ of the field at the disc's column starts", fontsize=9)
    ax[1].hist(t[fin], bins=80)
    ax[1].set_xlabel("τ at the outer surface")
    ax[1].set_title("distribution", fontsize=9)
    fig.suptitle(title, fontsize=10)
    plt.tight_layout()
    plt.savefig(path, dpi=70)
    plt.close()
    return DL.spread(t)


def sections_figure(tr: dict[str, Any], M: np.ndarray, z: np.ndarray, lam: np.ndarray, path: Path, title: str
                    ) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from baillarger import flatten as FL

    uv = tr["uv"]
    u = tr["u"]
    e3 = np.log(np.where(M, tr["echoes"][..., 2], np.nan))
    after = FL.resample(np.nan_to_num(e3)[None], np.full(len(z), M.shape[1]), z, D5.STEP)[0]
    after_ok = FL.resample(M[None].astype(float), np.full(len(z), M.shape[1]), z, D5.STEP)[0]
    after = np.where(after_ok > 0.999, after, np.nan)
    fin = e3[np.isfinite(e3)]
    lo, hi = np.percentile(fin, [1, 99])
    fig, ax = plt.subplots(2, 2, figsize=(16, 9), constrained_layout=True)
    for row, (axis, name) in enumerate(((1, "along u (|v| < 0.08 mm)"), (0, "along v (|u| < 0.08 mm)"))):
        sel = np.flatnonzero(np.abs(uv[:, axis]) < 0.08)
        sel = sel[np.argsort(uv[sel, 1 - axis])]
        a = ax[row, 0]
        a.imshow(e3[sel].T, aspect="auto", cmap="gray", vmin=lo, vmax=hi,
                 extent=(-0.5, len(sel) - 0.5, u[-1] + D5.STEP / 2, u[0] - D5.STEP / 2), interpolation="nearest")
        for j in range(0, len(lam), 5):
            a.plot(np.arange(len(sel)), z[sel, j], lw=0.5, color="orange")
        a.set_ylim(u[-1], u[0])
        a.set_title(f"before, {name}: log echo 3 against u; horizons every 0.4 (orange)", fontsize=9)
        a.set_ylabel("u = −τ start")
        b = ax[row, 1]
        b.imshow(after[sel].T, aspect="auto", cmap="gray", vmin=lo, vmax=hi,
                 extent=(-0.5, len(sel) - 0.5, lam[-1] + D5.DTAU / 2, lam[0] - D5.DTAU / 2), interpolation="nearest")
        b.set_title(f"after, {name}: log echo 3 at the levels λ", fontsize=9)
        b.set_ylabel("λ = −τ D5")
        for q in (a, b):
            q.set_xlabel(f"trace, ordered by flat position ({len(sel)} traces)")
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("box_dir", "surface_dir", "start_dir", "traces_dir", "out_dir"):
        ap.add_argument(a, type=Path)
    ap.add_argument("--mu", type=float, default=0.0)
    ap.add_argument("--echoes", default="1,2")
    a = ap.parse_args()
    echoes = tuple(int(x) - 1 for x in a.echoes.split(","))
    if any(e not in (0, 1) for e in echoes):
        raise SystemExit("features are echoes 1 and 2 only")
    tag = "e" + "".join(str(e + 1) for e in echoes)
    run = PL.Run(a.out_dir, dict(
        Mu=a.mu, FeatureEchoes1Based=[e + 1 for e in echoes], StartLevel=D5.START_LEVEL, EndDepth=D5.END_DEPTH,
        Step=D5.STEP, DTau=D5.DTAU, SigD=D5.SIG_D, SigW=D5.SIG_W, SMax=D5.SMAX, Strain=D5.STRAIN, LagStep=D5.DL_MM,
        PairDistances=D5.PAIR_DISTANCES, PairsPerDistance=D5.PAIRS_PER_DISTANCE, PairSeed=D5.PAIR_SEED,
        Eps=D5.EPS, Anchor=None, Outer=D5.N_OUTER, MonotoneEps=D5.MONO_EPS, Levels=[D5.LAM_LO, D5.LAM_HI],
        MinNeighbours=DL.MIN_NEIGHBOURS, WriteBackSigmaVoxels=1.0, MinSmoothedWeight=DL.W2_MIN_WEIGHT,
        Matches=str(a.traces_dir / f"matches-{tag}.npz")))
    run.note("reading: the neighbours of a trace, also in the μ rows, are the starts that are 26-neighbours on the grid "
             "(traces have no mesh)")
    run.note("reading: the gauge (mean of r 0 per level) is set per connected piece of the pair graph after each solve; "
             "the monotone step then moves the mean off 0 (gauge_max_abs_mean_after_monotone)")
    run.note("reading: lags on a grid of 0.01, so the strain limit 0.25 is one lag step per 0.04 sample")
    run.note("reading: before the first and after the last sample valid in both traces, s is held at its value there")
    box = PL.load_box(a.box_dir)
    T = ensure_traces(box, a.surface_dir, a.start_dir, a.traces_dir)
    tr, pp = T["tr"], T["pairs"]
    pairs, cls, dist = pp["pairs"], pp["cls"], pp["dist"]
    M = D5.valid_of(tr["echoes"], tr["xyz"])
    N = len(M)
    F, sds = DL.features(tr["echoes"].astype(np.float64), M, echoes)
    run.count(Traces=N, ValidShare=round(float(M.mean()), 4), FeatureSD=sds, Pairs=int(len(pairs)),
              TracesJson=json.loads((a.traces_dir / "traces.json").read_text()))
    mt = ensure_matches(a.traces_dir, F, M, pairs, tag)
    S, W = mt["shift"].astype(np.float64), mt["weight"].astype(np.float64)
    wpos = W > 0
    mv = M[pairs[:, 0]]
    run.count(MatchSeconds=float(mt["seconds"]), EnergyRef=float(mt["energy_ref"]),
              Shifts=DL.spread(S[wpos]), ShiftShareAtBound=round(float((np.abs(S[wpos]) >= D5.SMAX - 1e-6).mean()), 4),
              Weights=DL.spread(W[mv]), WeightZeroShare=round(float((~wpos[mv]).mean()), 4),
              ShiftsByClass={str(c): DL.spread(np.abs(S[cls == c][wpos[cls == c]])) for c in np.unique(cls)},
              WeightsByClass={str(c): DL.spread(W[cls == c][mv[cls == c]]) for c in np.unique(cls)})
    miss, miss_v = D5.missing_share(mt["valid"], M, pairs)
    run.count(PathShareOverMissing=dict(all=DL.spread(miss), **{str(c): DL.spread(miss[cls == c]) for c in np.unique(cls)}),
              PathShareOverMissing_ofVsSamples=dict(all=DL.spread(miss_v), **{str(c): DL.spread(miss_v[cls == c])
                                                                          for c in np.unique(cls)}),
              PairsWithNoValidSample=int((~mt["valid"].any(1)).sum()))
    t0 = time.time()
    nb = pairs[cls == 0]
    lam, r, info = D5.fit_d5(pairs, S, W, N, a.mu, nb, log=log)
    z = lam[None] + r
    run.count(FitSeconds=round(time.time() - t0, 1), FitInfo=info, Levels=len(lam), R=DL.spread(r),
              LevelSupport=D5.level_support(pairs, S, W, r, lam, M),
              GaugeMeanByLevel={f"{t:.2f}": round(float(r[:, j].mean()), 5) for j, t in enumerate(lam)},
              RByLevel={f"{t:.2f}": DL.spread(r[:, j]) for j, t in enumerate(lam) if j % 5 == 0},
              StretchByLevel={f"{lam[j]:.2f}": [round(float(q), 4) for q in np.percentile(
                  np.diff(z, axis=1)[:, j] / D5.DTAU, [5, 50, 95])] for j in range(0, len(lam) - 1, 5)})
    np.savez_compressed(a.out_dir / "horizons.npz", lam=lam, r=r, z=z, u=tr["u"], uv=tr["uv"], start=tr["start"])

    t0 = time.time()
    lev = D5.levels_at(z, lam, tr["u"])
    lev = np.where(M, lev, np.nan)
    delta = tr["u"][None] - lev
    tstart = TL.read_field(a.start_dir).astype(np.float64)
    dom = np.isfinite(tstart)
    d2, src, finfo = DL.writeback2(tr["xyz"].astype(np.float64), delta, dom, 1.0)
    t5 = np.where(dom, tstart + d2, np.nan)
    TL.write_field(a.out_dir, TL.TAU, t5, box)
    TL.write_field(a.out_dir, D5.DELTA, np.where(dom, d2, np.nan), box)
    patch = PL.patch_mask(box)
    rb = DL.trilinear(d2, tr["xyz"].astype(np.float64))
    err = np.abs(rb - delta)
    run.count(WriteSeconds=round(time.time() - t0, 1), Fill=finfo, DomainVoxels=int(dom.sum()),
              Measured=int((src == 1).sum()), Filled=int((src == 2).sum()), NoneInDomain=int((dom & (src == 0)).sum()),
              PatchVoxelsMeasured=int((patch & (src == 1)).sum()), PatchVoxels=int(patch.sum()),
              SamplesWithLevel=int(np.isfinite(lev).sum()), SamplesValid=int(M.sum()),
              SamplesValidWithoutLevel=int((M & ~np.isfinite(lev)).sum()),
              TopSampleLevel=DL.spread(lev[:, 0]), Delta=DL.spread(delta),
              ReadbackAbsError_p50_p95_max=[round(float(q), 5) for q in np.nanpercentile(err, [50, 95, 100])])
    cols = dict(np.load(a.start_dir / "columns" / "columns.npz"))
    name = a.out_dir.name
    with np.errstate(invalid="ignore"):
        pos = dom & (t5 > 0)
    run.count(PositiveTauTissueVoxels=dict(Patch=int((pos & patch).sum()), Omega=int(pos.sum()),
                                           Values_patch=DL.spread(t5[pos & patch]),
                                           DepthInStart_patch=DL.spread(-tstart[pos & patch])))
    fc = D5.continued_d5(t5, d2, TL.load_surface(a.surface_dir, box))
    run.count(TauAtOuterSurface=tau_top_figure(fc, pos & patch, cols, a.out_dir / "tau-top.png",
                                               f"{name}: τ at the outer surface (S2c), disc columns' starts"))
    sections_figure(tr, M, z, lam, a.out_dir / "sections.png",
                    f"{name}: log echo 3 of the traces through the flat map's centre, before and after")
    run.done()
    log(f"done {name}")


if __name__ == "__main__":
    main()
