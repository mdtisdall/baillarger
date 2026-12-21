"""Work item 4 of docs/plans/patch-outside-in.md: the summary of the D3
smoothness sweep (F1 to F4). No fit.

    patch_d3_smooth_report.py START_DIR COLUMNS_SUFFIX D0_COLUMNS EDGES_NPZ RUNS_ROOT OUT_DIR FIG_DIR
        --series LABEL=NAME:MU,NAME:MU,... [--series ...] [--maps-only]

START_DIR: the start field (item-3/<S>/<box>/D0). COLUMNS_SUFFIX: D3's
columns (columns-end4.4<suffix>). D0_COLUMNS: item 3's columns.npz of the
start field. EDGES_NPZ: item 3's contrast edge of it (edges/<letter>_<box>.npz).
RUNS_ROOT: item-4/<S>/<box>, holding for each NAME: NAME/,
check-fixed-point-NAME/, diag/outer12-NAME/ and NAME-lo20/ (the in-fit
leave-out). A series is one energy reference, its runs in increasing μ, the
first μ = 0. --maps-only: the r maps of the runs present, nothing else.

Per run, by level band (patch_d3_diag.BANDS):
- |r| p50 / p95 of the first r and of the fixed-point second pass;
- the outer iterations to 12: weighted rms and |r_k − r_(k−1)| p50 / p95 at
  4, 8, 12; SD of r12 − r4; CG flags and relative residuals of the run's own
  four outer iterations;
- roughness |r_w − r_v| over the mesh-edge pairs (p50 / p90); at λ = 1.2,
  2.0, 2.8 the SD of the 0.5 mm tangential mean of r (over the columns
  within 0.5 mm on the flat map, the column included) and the SD of r minus
  it;
- reversals (columns with Δz ≤ 0; the intervals with most) and 1 + dr/dλ
  p1 / p50 / p99 (run.json);
- echo 3's explained variance (patch_d3_sweep.ev_echo3: each column's own
  raw echo 3 at its own horizons, never averaged, to the edge + 0.5);
- |z − z(μ = 0)| and |z − z(previous μ)| p50 / p95;
- the level at the contrast edge and at the darkest band (item 3's per-column
  coordinates: edge_depth of EDGES_NPZ; the band = patch_tau_measures.
  darkest_band's fraction × depth_wm on D0_COLUMNS), each mapped to a level
  through the column's horizons (flatten.tau_of); their spread (p5, p25, p50,
  p75, p95, SD) over the columns, and the band-against-edge least-squares
  slope and Spearman ρ over the columns with both; for D0 with no warp the
  level is the coordinate itself.
- F3: echo 3's explained variance on the left-out columns only (NAME-lo20's
  left_out), from the leave-out fit, from the full fit (NAME) and with no
  warp.
Figures: r maps at λ = 1.2, 2.0, 2.8 (rows μ, one figure per series, one
colour range per level across all series); after-warp sections of echo 3
(un-averaged; rows μ, a column per series, the before panel on top).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from scipy import stats
from scipy.spatial import cKDTree

import patch_d3_lib as DL
from baillarger import flatten as FL
from patch_d3 import section_rows
from patch_d3_diag import BANDS, band_cols, pq
from patch_d3_sweep import ev_echo3

MAP_LEVELS = (1.2, 2.0, 2.8)
TANGENT_MM = 0.5


def spread5(x: np.ndarray) -> dict[str, Any]:
    x = x[np.isfinite(x)]
    if x.size < 3:
        return dict(n=int(x.size))
    return dict(n=int(x.size), p5_p25_p50_p75_p95=[round(float(q), 4) for q in np.percentile(x, [5, 25, 50, 75, 95])],
                SD=round(float(np.std(x)), 4))


def edge_band(lam_e: np.ndarray, lam_b: np.ndarray) -> dict[str, Any]:
    both = np.isfinite(lam_e) & np.isfinite(lam_b)
    out: dict[str, Any] = dict(AtEdge=spread5(lam_e), AtBand=spread5(lam_b), BandVsEdge=dict(n=int(both.sum())))
    if both.sum() >= 3:
        rho, p = stats.spearmanr(lam_b[both], lam_e[both])
        out["BandVsEdge"].update(Slope=round(float(np.polyfit(lam_e[both], lam_b[both], 1)[0]), 4),
                                 SpearmanRho=round(float(rho), 4), SpearmanP=float(p))
    return out


def level_of(depth: np.ndarray, z: np.ndarray, tau: np.ndarray) -> np.ndarray:
    ok = np.isfinite(depth)
    out = np.full(len(depth), np.nan)
    out[ok] = FL.tau_of(depth[ok], z[ok], tau)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("start_dir", "suffix", "d0_columns", "edges", "root", "out_dir", "fig_dir"):
        ap.add_argument(a)
    ap.add_argument("--series", action="append", required=True)
    ap.add_argument("--maps-only", action="store_true")
    a = ap.parse_args()
    root, out_p, fig_p = Path(a.root), Path(a.out_dir), Path(a.fig_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    series: list[tuple[str, list[tuple[str, float]]]] = []
    for s in a.series:
        lab, rest = s.split("=")
        series.append((lab, [(x.split(":")[0], float(x.split(":")[1])) for x in rest.split(",")]))
    cols = DL.load_columns(Path(a.start_dir), suffix=a.suffix)
    N = len(cols.vertex)
    R: dict[str, np.ndarray] = {}
    Z: dict[str, np.ndarray] = {}
    tau = None
    for _, runs in series:
        for name, _mu in runs:
            if (root / name / "horizons.npz").exists():
                with np.load(root / name / "horizons.npz") as h:
                    R[name], Z[name], tau = h["r"], h["z"], h["tau"]
    assert tau is not None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gu, gv, gc = cols.raw["grid_u"], cols.raw["grid_v"], cols.raw["grid_col"]
    lims = {}
    for lv in MAP_LEVELS:
        j = int(round(lv / DL.DTAU))
        lims[lv] = max(float(np.nanpercentile(np.abs(r[:, j]), 99)) for r in R.values())
    for lab, runs in series:
        present = [(n, m) for n, m in runs if n in R]
        if not present:
            continue
        fig, ax = plt.subplots(len(present), len(MAP_LEVELS), figsize=(5 * len(MAP_LEVELS), 4.2 * len(present)),
                               constrained_layout=True, squeeze=False)
        for i, lv in enumerate(MAP_LEVELS):
            j = int(round(lv / DL.DTAU))
            for k, (name, mu) in enumerate(present):
                img = np.where(gc >= 0, R[name][np.maximum(gc, 0), j], np.nan)
                im = ax[k, i].imshow(img.T, origin="lower", cmap="RdBu_r", vmin=-lims[lv], vmax=lims[lv],
                                     extent=(gu[0] - 0.08, gu[-1] + 0.08, gv[0] - 0.08, gv[-1] + 0.08))
                ax[k, i].set_title(f"{name} (μ = {mu:g}, {lab}): r at λ = {lv:g}", fontsize=8)
                fig.colorbar(im, ax=ax[k, i], shrink=0.8)
        fig.savefig(fig_p / f"d3-mu-r-maps-{lab}.png", dpi=70)
        plt.close(fig)
    if a.maps_only:
        return

    # item 3's per-column edge and darkest band, in this column order
    import patch_tau_measures as TM

    z3 = dict(np.load(a.d0_columns))
    v3 = np.asarray(z3["vertex"], np.int64)
    H0 = np.zeros(int(max(v3.max(), cols.vertex.max())) + 1)
    _, fmin, _ = TM.darkest_band(z3, H0)
    band3 = fmin * np.asarray(z3["depth_wm"], np.float64)
    with np.load(a.edges) as ze:
        edge3 = np.asarray(ze["edge_depth"], np.float64)
        lim3 = np.asarray(ze["limit_depth"], np.float64)
    idx = {int(v): i for i, v in enumerate(v3)}
    m3 = np.array([idx.get(int(v), -1) for v in cols.vertex])
    pick = lambda x: np.where(m3 >= 0, x[np.maximum(m3, 0)], np.nan)  # noqa: E731
    edge, band, lim = pick(edge3), pick(band3), pick(lim3)

    e3 = np.where(cols.valid, cols.echoes[..., 2], np.nan)
    ns = np.full(N, e3.shape[1])
    pairs = np.load(root / series[0][1][0][0] / "shifts.npz")["pairs"]  # all mesh-edge pairs (μ = 0 run)
    tree = cKDTree(cols.uv)
    nb = tree.query_ball_point(cols.uv, TANGENT_MM)
    z0 = np.broadcast_to(tau[None], (N, len(tau))).copy()
    res: dict[str, Any] = dict(
        D0NoWarp=dict(Echo3=ev_echo3(e3, ns, z0, tau, lim), EdgeBand=edge_band(edge, band)),
        ItemThreeColumnsMapped=int((m3 >= 0).sum()), EdgeColumns=int(np.isfinite(edge).sum()),
        BandColumns=int(np.isfinite(band).sum()), Series={})
    for lab, runs in series:
        S: dict[str, Any] = {}
        first, prev = runs[0][0], None
        for name, mu in runs:
            r, z = R[name], Z[name]
            rc = json.loads((root / name / "run.json").read_text())["Counts"]
            fp = np.load(root / f"check-fixed-point-{name}" / "horizons.npz")["r"]
            oc = json.loads((root / "diag" / f"outer12-{name}" / "run.json").read_text())["Counts"]
            it = oc["Iterations"]
            rec: dict[str, Any] = dict(
                Mu=mu, FitInfo=[dict(cg=i["cg_iters"], flag=i["cg_flag"], rel=i.get("cg_rel_residual"),
                                     rms=round(i["weighted_rms_mm"], 5), smooth=i.get("smooth_rms"))
                                for i in rc["FitInfo"]],
                EnergyRefMedian=rc.get("EnergyRefMedian"), EnergyRefNoise=rc.get("EnergyRefNoise"),
                EnergyRefUsed=rc["EnergyRef"], ShiftShareAtBound=rc["ShiftShareAtBound"],
                Reversals=dict(Columns=rc["Reversals"]["ColumnsWithReversal"],
                               Stretch=rc["Reversals"]["Stretch_p1_p5_p50_p95_p99"],
                               Top=sorted(rc["Reversals"]["LevelIntervalsWhereReversed"].items(),
                                          key=lambda x: -x[1])[:5]),
                Outer={str(k + 1): dict(rms=round(it[k]["weighted_rms_mm"], 5),
                                        dR_p50_p95=it[k]["dR_p50_p95_max"][:2],
                                        flag=it[k]["cg_flag"], rel=it[k].get("cg_rel_residual"))
                       for k in (3, 7, 11)},
                R12MinusR4_SD=oc["RFinalMinusRef"]["SD"],
                Echo3=ev_echo3(e3, ns, z, tau, lim),
                EdgeBand=edge_band(level_of(edge, z, tau), level_of(band, z, tau)),
                Offsets={}, Bands={})
            for lv in MAP_LEVELS:
                j = int(round(lv / DL.DTAU))
                mean = np.array([r[k, j].mean() for k in nb])
                rec["Offsets"][f"{lv:g}"] = dict(SD_mean05=round(float(np.std(mean)), 4),
                                                 SD_r_minus_mean05=round(float(np.std(r[:, j] - mean)), 4))
            dr = np.abs(r[pairs[:, 0]] - r[pairs[:, 1]])
            for a_, b_ in BANDS:
                j = band_cols(tau, a_, b_)
                rec["Bands"][f"{a_:g}-{b_:g}"] = dict(
                    FirstR=pq(np.abs(r[:, j]), [50, 95]), SecondR=pq(np.abs(fp[:, j]), [50, 95]),
                    Roughness=pq(dr[:, j], [50, 90]),
                    DzFromMu0=pq(np.abs(z[:, j] - Z[first][:, j]), [50, 95]),
                    DzFromPrevious=(pq(np.abs(z[:, j] - Z[prev][:, j]), [50, 95]) if prev else None))
            lo_dir = root / f"{name}-lo20"
            if (lo_dir / "horizons.npz").exists():
                with np.load(lo_dir / "horizons.npz") as h:
                    zl, out = h["z"], h["left_out"].astype(bool)
                rec["LeftOut"] = dict(Columns=int(out.sum()),
                                      LeaveOutFit=ev_echo3(e3[out], ns[out], zl[out], tau, lim[out]),
                                      FullFit=ev_echo3(e3[out], ns[out], z[out], tau, lim[out]),
                                      NoWarp=ev_echo3(e3[out], ns[out], z0[out], tau, lim[out]),
                                      AbsZLeaveOutMinusFull=pq(np.abs(zl[out] - z[out]), [50, 95]))
            S[name] = rec
            prev = name
        res["Series"][lab] = S
    (out_p / "smooth.json").write_text(json.dumps(res, indent=1))

    le3 = np.log(e3)
    lo, hi = np.nanpercentile(le3, [1, 99])
    name0, cc = section_rows(cols.raw)[0]
    c = cc[cc >= 0]
    nmu = max(len(r) for _, r in series)
    fig, ax = plt.subplots(nmu + 1, len(series), figsize=(6 * len(series), 2.6 * (nmu + 1)),
                           constrained_layout=True, squeeze=False)
    for si, (lab, runs) in enumerate(series):
        ax[0, si].imshow(le3[c].T, aspect="auto", cmap="gray", vmin=lo, vmax=hi,
                         extent=(-0.5, len(c) - 0.5, cols.u[-1] + DL.STEP / 2, cols.u[0] - DL.STEP / 2))
        ax[0, si].set_title(f"before, {name0}: log echo 3 against u", fontsize=8)
        for k, (name, mu) in enumerate(runs):
            aft = FL.resample(le3[None], ns, Z[name], DL.STEP)[0]
            ax[k + 1, si].imshow(aft[c].T, aspect="auto", cmap="gray", vmin=lo, vmax=hi,
                                 extent=(-0.5, len(c) - 0.5, tau[-1] + DL.DTAU / 2, tau[0] - DL.DTAU / 2))
            ax[k + 1, si].set_title(f"{name} (μ = {mu:g}, {lab}): echo 3 at the levels", fontsize=8)
    fig.savefig(fig_p / "d3-mu-sections.png", dpi=70)
    plt.close(fig)
    print("done")


if __name__ == "__main__":
    main()
