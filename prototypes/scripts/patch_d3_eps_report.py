"""Work item 4 of docs/plans/patch-outside-in.md, step H2: the stiffness ε
along the column at a fixed μ, summarised. No fit.

    patch_d3_eps_report.py START_DIR D0_COLUMNS EDGES_NPZ RUNS_ROOT OUT_DIR FIG_DIR
        --runs NAME:EPS[:MU],... [--edge-limited NAME] [--columns-suffix=-u0] [--map-eps 0.05,0.2,0.8]
        [--map-runs NAME,...] [--sections NAME,...]

For each run NAME (and NAME-lo20, its in-fit leave-out), as F's table: the
data rms (last outer iteration), reversal columns, 1 + dr/dλ p1/p50/p99,
echo 3's explained variance (patch_d3_sweep.ev_echo3) over all levels and by
band, the spread of the level at the contrast edge and at the darkest band
(patch_d3_smooth_report: item 3's coordinates mapped through the horizons),
band against edge slope and ρ, and the left-out columns' explained variance.

Displacements, per column: d_edge = λ_edge − u_edge and d_band = λ_band −
u_band (the level a structure gets minus its start coordinate); the slope
(least squares, d_band on d_edge) and Spearman ρ over the columns with both,
a scatter figure for each run and maps on the flat grid for --map-eps (μ =
10) and --map-runs. MU defaults to 10. --sections: echo 3 after the warp
along item 2's first section line, one row per run, no warp on top
(d3-eps-sections.png).
--edge-limited NAME: a run with --feature-edge-limit; its band level SD and
echo 3 in 0.8–1.6 (and the rest of the row).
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

import patch_d3_lib as DL
from patch_d3_smooth_report import edge_band, level_of
from patch_d3_sweep import ev_echo3


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("start_dir", "d0_columns", "edges", "root", "out_dir", "fig_dir"):
        ap.add_argument(x, type=Path)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--edge-limited", default=None)
    ap.add_argument("--columns-suffix", default="")
    ap.add_argument("--map-eps", default="0.05,0.2,0.8")
    ap.add_argument("--map-runs", default="")
    ap.add_argument("--sections", default="")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    runs = [(x.split(":")[0], float(x.split(":")[1])) for x in a.runs.split(",")]
    mus = {x.split(":")[0]: (float(x.split(":")[2]) if x.count(":") >= 2 else 10.0) for x in a.runs.split(",")}
    lab = {n: f"ε = {e:g}, μ = {mus[n]:g}" for n, e in runs}
    cols = DL.load_columns(a.start_dir, suffix=a.columns_suffix)
    N = len(cols.vertex)
    import patch_tau_measures as TM

    z3 = dict(np.load(a.d0_columns))
    v3 = np.asarray(z3["vertex"], np.int64)
    _, fmin, _ = TM.darkest_band(z3, np.zeros(int(max(v3.max(), cols.vertex.max())) + 1))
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

    def row(name: str) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        with np.load(a.root / name / "horizons.npz") as h:
            z, tau = h["z"], h["tau"]
        rc = json.loads((a.root / name / "run.json").read_text())["Counts"]
        le, lb = level_of(edge, z, tau), level_of(band, z, tau)
        rec: dict[str, Any] = dict(
            DataRMS=round(rc["FitInfo"][-1]["weighted_rms_mm"], 5),
            CG=[i["cg_iters"] for i in rc["FitInfo"]], CGFlag=[i["cg_flag"] for i in rc["FitInfo"]],
            ReversalColumns=rc["Reversals"]["ColumnsWithReversal"],
            Stretch=rc["Reversals"]["Stretch_p1_p5_p50_p95_p99"], Echo3=ev_echo3(e3, ns, z, tau, lim),
            EdgeBand=edge_band(le, lb))
        if "ValidSamplesAfter" in rc:
            rec["FeatureEdgeLimit"] = {k: rc[k] for k in ("FeatureEdgeLimitColumns", "FeatureEdgeLimitColumnsWithoutEdge",
                                                          "ValidSamplesBefore", "ValidSamplesAfter")}
        lo = a.root / f"{name}-lo20" / "horizons.npz"
        if lo.exists():
            with np.load(lo) as h:
                zl, out = h["z"], h["left_out"].astype(bool)
            z0 = np.broadcast_to(tau[None], z.shape)
            rec["LeftOut"] = dict(Columns=int(out.sum()),
                                  LeaveOutFit=ev_echo3(e3[out], ns[out], zl[out], tau, lim[out])["All"],
                                  FullFit=ev_echo3(e3[out], ns[out], z[out], tau, lim[out])["All"],
                                  NoWarp=ev_echo3(e3[out], ns[out], np.ascontiguousarray(z0[out]), tau, lim[out])["All"])
        de, db = le - edge, lb - band
        both = np.isfinite(de) & np.isfinite(db)
        rho, p = stats.spearmanr(db[both], de[both])
        rec["Displacement"] = dict(n=int(both.sum()), Slope=round(float(np.polyfit(de[both], db[both], 1)[0]), 4),
                                   SpearmanRho=round(float(rho), 4), SpearmanP=float(p),
                                   Edge_p5_p50_p95=[round(float(x), 4) for x in np.percentile(de[both], [5, 50, 95])],
                                   Band_p5_p50_p95=[round(float(x), 4) for x in np.percentile(db[both], [5, 50, 95])])
        return rec, de, db

    res: dict[str, Any] = dict(D0NoWarp=dict(EdgeBand=edge_band(edge, band)), Runs={})
    disp: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, eps in runs:
        rec, de, db = row(name)
        rec["Eps"] = eps
        rec["Mu"] = mus[name]
        res["Runs"][name] = rec
        disp[name] = (de, db)
    if a.edge_limited:
        res["EdgeLimited"], _, _ = row(a.edge_limited)
    (a.out_dir / "eps.json").write_text(json.dumps(res, indent=1))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, len(runs), figsize=(4 * len(runs), 4), constrained_layout=True, squeeze=False)
    for k, (name, eps) in enumerate(runs):
        de, db = disp[name]
        both = np.isfinite(de) & np.isfinite(db)
        ax[0, k].scatter(de[both], db[both], s=1, alpha=0.2)
        ax[0, k].axhline(0, color="k", lw=0.5)
        ax[0, k].axvline(0, color="k", lw=0.5)
        d = res["Runs"][name]["Displacement"]
        ax[0, k].set_title(f"{lab[name]}: slope {d['Slope']:.3f}, ρ {d['SpearmanRho']:.3f}", fontsize=8)
        ax[0, k].set_xlabel("λ_edge − u_edge")
        ax[0, k].set_ylabel("λ_band − u_band")
    fig.savefig(a.fig_dir / "d3-eps-displacement-scatter.png", dpi=80)
    plt.close(fig)
    meps = [float(x) for x in a.map_eps.split(",")]
    sel = [(n, e) for n, e in runs if mus[n] == 10.0 and any(abs(e - m) < 1e-9 for m in meps)]
    sel += [(n, e) for n, e in runs if n in a.map_runs.split(",")]
    gu, gv, gc = cols.raw["grid_u"], cols.raw["grid_v"], cols.raw["grid_col"]
    ext = (gu[0] - 0.08, gu[-1] + 0.08, gv[0] - 0.08, gv[-1] + 0.08)
    vm = max(float(np.nanpercentile(np.abs(np.r_[disp[n][0], disp[n][1]]), 99)) for n, _ in sel)
    fig, ax = plt.subplots(len(sel), 2, figsize=(10, 4.2 * len(sel)), constrained_layout=True, squeeze=False)
    for k, (name, eps) in enumerate(sel):
        for j, (arr, lab_) in enumerate(((disp[name][0], "λ_edge − u_edge"), (disp[name][1], "λ_band − u_band"))):
            img = np.where(gc >= 0, arr[np.maximum(gc, 0)], np.nan)
            im = ax[k, j].imshow(img.T, origin="lower", cmap="RdBu_r", vmin=-vm, vmax=vm, extent=ext)
            ax[k, j].set_title(f"{lab[name]}: {lab_}", fontsize=8)
            fig.colorbar(im, ax=ax[k, j], shrink=0.8)
    fig.savefig(a.fig_dir / "d3-eps-displacement-maps.png", dpi=70)
    plt.close(fig)
    if a.sections:
        from baillarger import flatten as FL
        from patch_d3 import section_rows

        le3 = np.log(e3)
        lo, hi = np.nanpercentile(le3, [1, 99])
        name0, cc = section_rows(cols.raw)[0]
        c = cc[cc >= 0]
        sec = a.sections.split(",")
        fig, ax = plt.subplots(len(sec) + 1, 1, figsize=(8, 2.6 * (len(sec) + 1)), constrained_layout=True,
                               squeeze=False)
        ax[0, 0].imshow(le3[c].T, aspect="auto", cmap="gray", vmin=lo, vmax=hi,
                        extent=(-0.5, len(c) - 0.5, cols.u[-1] + DL.STEP / 2, cols.u[0] - DL.STEP / 2))
        ax[0, 0].set_title(f"no warp, {name0}: log echo 3 against u", fontsize=8)
        for k, name in enumerate(sec):
            with np.load(a.root / name / "horizons.npz") as h:
                z, tau = h["z"], h["tau"]
            aft = FL.resample(le3[None], ns, z, DL.STEP)[0]
            ax[k + 1, 0].imshow(aft[c].T, aspect="auto", cmap="gray", vmin=lo, vmax=hi,
                                extent=(-0.5, len(c) - 0.5, tau[-1] + DL.DTAU / 2, tau[0] - DL.DTAU / 2))
            ax[k + 1, 0].set_title(f"{lab[name]}: log echo 3 at the levels", fontsize=8)
        fig.savefig(a.fig_dir / "d3-eps-sections.png", dpi=70)
        plt.close(fig)
    print("done")


if __name__ == "__main__":
    main()
