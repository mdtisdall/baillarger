"""Work item 4 of docs/plans/patch-outside-in.md: the summary of a D3
diagnostic sweep over the features' tangential disc mean ρ (E1). No fit.

    patch_d3_sweep.py START_DIR COLUMNS_SUFFIX D0_COLUMNS EDGES_NPZ RUNS_ROOT OUT_DIR FIG_DIR NAME:RHO [NAME:RHO ...]

START_DIR: the start field (item-3/<S>/<box>/D0). COLUMNS_SUFFIX: D3's
columns (columns-end4.4<suffix>). D0_COLUMNS: item 3's columns.npz of the
start field (its vertex order maps the edges). EDGES_NPZ: item 3's contrast
edge of the start field (measures/edges/<letter>_<box>.npz, limit_depth = the
edge + 0.5 mm). RUNS_ROOT: item-4/<S>/<box>, holding NAME/,
check-fixed-point-NAME/, diag/outer12-NAME/, diag/closure-NAME/ for every
NAME. Writes OUT_DIR/sweep.json, sweep.md and the figures.

- Horizons: |z − z(ρ = first)| and |z − z(previous ρ)|, p50 / p95 by level band.
- Echo 3, the measure that the fit does not own: each column's own raw echo
  3 (never averaged) resampled at its own horizons z_v(λ) (flatten.resample);
  bins = the levels; the samples with z_v(λ) ≤ the column's limit (the
  contrast edge + 0.5 mm, in u); EV = 1 − (mean over levels of the variance
  within a level) / (the variance), and EVp with the within-level variances
  pooled by count (item 3's `explained`), over all those levels and in the
  six level bands; "D0, no warp" is z = λ.
- Figures: one row per ρ of the after-warp section of echo 3 along u
  (un-averaged; the before panel first, same grey range); r maps at λ = 1.2,
  2.0, 2.8, one row per ρ, the same colour range per level.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

import patch_d3_lib as DL
from baillarger import flatten as FL
from patch_d3 import section_rows
from patch_d3_diag import BANDS, band_cols, pq

MAP_LEVELS = (1.2, 2.0, 2.8)


def explained(x: np.ndarray, b: np.ndarray, nb: int) -> dict[str, Any]:
    ok = np.isfinite(x) & (b >= 0) & (b < nb)
    x, b = x[ok], b[ok]
    if len(x) < 3:
        return dict(EV=None, EVp=None, n=int(len(x)))
    V = x.var()
    cnt = np.bincount(b, minlength=nb).astype(float)
    s1 = np.bincount(b, x, minlength=nb)
    s2 = np.bincount(b, x * x, minlength=nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = s2 / cnt - (s1 / cnt) ** 2
    use = cnt >= 2
    W = float(np.mean(var[use]))
    Wp = float(np.sum(var[use] * cnt[use]) / cnt[use].sum())
    return dict(EV=round(1 - W / V, 4), EVp=round(1 - Wp / V, 4), n=int(len(x)))


def ev_echo3(e3: np.ndarray, ns: np.ndarray, z: np.ndarray, tau: np.ndarray, lim: np.ndarray) -> dict[str, Any]:
    x = FL.resample(e3[None], ns, z, DL.STEP)[0]
    keep = z <= lim[:, None]
    x = np.where(keep, x, np.nan)
    B = np.broadcast_to(np.arange(len(tau))[None], x.shape)
    out = dict(All=explained(x.ravel(), B.ravel(), len(tau)))
    for a, b in BANDS:
        j = band_cols(tau, a, b)
        out[f"{a:g}-{b:g}"] = explained(x[:, j].ravel(), (B[:, j] - j[0]).ravel(), len(j))
    return out


def main(argv: list[str]) -> None:
    if len(argv) < 8:
        raise SystemExit(__doc__)
    start_dir, suffix, d0_cols, edges, root, out_dir, fig_dir = argv[:7]
    runs = [(a.split(":")[0], float(a.split(":")[1])) for a in argv[7:]]
    root_p, out_p, fig_p = Path(root), Path(out_dir), Path(fig_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    cols = DL.load_columns(Path(start_dir), suffix=suffix)
    with np.load(d0_cols) as zc:
        v3 = zc["vertex"]
    with np.load(edges) as ze:
        lim3 = np.asarray(ze["limit_depth"], np.float64)
    idx = {int(v): i for i, v in enumerate(v3)}
    lim = np.array([lim3[idx[int(v)]] if int(v) in idx else np.nan for v in cols.vertex])
    e3 = np.where(cols.valid, cols.echoes[..., 2], np.nan)
    ns = np.full(len(e3), e3.shape[1])
    res: dict[str, Any] = dict(LimitColumns=int(np.isfinite(lim).sum()), Runs={})
    Z: dict[str, np.ndarray] = {}
    R: dict[str, np.ndarray] = {}
    tau = None
    for name, rho in runs:
        with np.load(root_p / name / "horizons.npz") as h:
            Z[name], R[name], tau = h["z"], h["r"], h["tau"]
    assert tau is not None
    res["D0NoWarpEcho3"] = ev_echo3(e3, ns, np.broadcast_to(tau[None], Z[runs[0][0]].shape).copy(), tau, lim)
    first = runs[0][0]
    prev = None
    for name, rho in runs:
        rc = json.loads((root_p / name / "run.json").read_text())["Counts"]
        fp = np.load(root_p / f"check-fixed-point-{name}" / "horizons.npz")["r"]
        oc = json.loads((root_p / "diag" / f"outer12-{name}" / "run.json").read_text())["Counts"]
        cc = json.loads((root_p / "diag" / f"closure-{name}" / "run.json").read_text())["Counts"]
        it = oc["Iterations"]
        r = R[name]
        rr: dict[str, Any] = dict(
            Rho=rho, FeatureSDRatio=rc.get("FeatureSDRatioAfterDiscMean", [1.0, 1.0]),
            ShiftShareAtBound=rc["ShiftShareAtBound"], Reversals=rc["Reversals"],
            Outer={str(k + 1): dict(rms=round(it[k]["weighted_rms_mm"], 5), dR_p50_p95=it[k]["dR_p50_p95_max"][:2])
                   for k in (3, 7, 11)},
            R12MinusR4_SD=oc["RFinalMinusRef"]["SD"],
            Offsets=cc["Offsets"], RoughnessR=cc["RoughnessR"],
            ClosureStrong={k: dict(c=v["StrongAbsC_p50_p90_p99"][:2], s=v["StrongAbsS_p50_p90_p99"][:2])
                           for k, v in cc["Closure"].items()},
            Bands={}, Echo3=ev_echo3(e3, ns, Z[name], tau, lim))
        for a, b in BANDS:
            j = band_cols(tau, a, b)
            rr["Bands"][f"{a:g}-{b:g}"] = dict(
                FirstR=pq(np.abs(r[:, j]), [50, 95]), SecondR=pq(np.abs(fp[:, j]), [50, 95]),
                DzFromFirst=pq(np.abs(Z[name][:, j] - Z[first][:, j]), [50, 95]),
                DzFromPrevious=(pq(np.abs(Z[name][:, j] - Z[prev][:, j]), [50, 95]) if prev else None))
        res["Runs"][name] = rr
        prev = name
    (out_p / "sweep.json").write_text(json.dumps(res, indent=1))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    le3 = np.log(e3)
    lo, hi = np.nanpercentile(le3, [1, 99])
    name0, cc = section_rows(cols.raw)[0]
    c = cc[cc >= 0]
    fig, ax = plt.subplots(len(runs), 2, figsize=(11, 3.2 * len(runs)), constrained_layout=True, squeeze=False)
    for k, (name, rho) in enumerate(runs):
        ax[k, 0].imshow(le3[c].T, aspect="auto", cmap="gray", vmin=lo, vmax=hi,
                        extent=(-0.5, len(c) - 0.5, cols.u[-1] + DL.STEP / 2, cols.u[0] - DL.STEP / 2))
        ax[k, 0].set_title(f"before, {name0}: log echo 3 against u", fontsize=8)
        aft = FL.resample(le3[None], ns, Z[name], DL.STEP)[0]
        ax[k, 1].imshow(aft[c].T, aspect="auto", cmap="gray", vmin=lo, vmax=hi,
                        extent=(-0.5, len(c) - 0.5, tau[-1] + DL.DTAU / 2, tau[0] - DL.DTAU / 2))
        ax[k, 1].set_title(f"{name} (ρ = {rho:g} mm): echo 3 at the levels, un-averaged", fontsize=8)
    fig.savefig(fig_p / "d3-sweep-sections.png", dpi=75)
    plt.close(fig)
    gu, gv, gc = cols.raw["grid_u"], cols.raw["grid_v"], cols.raw["grid_col"]
    fig, ax = plt.subplots(len(runs), len(MAP_LEVELS), figsize=(5 * len(MAP_LEVELS), 4.2 * len(runs)),
                           constrained_layout=True, squeeze=False)
    for i, lv in enumerate(MAP_LEVELS):
        j = int(round(lv / DL.DTAU))
        lim_c = max(float(np.nanpercentile(np.abs(R[n][:, j]), 99)) for n, _ in runs)
        for k, (name, rho) in enumerate(runs):
            img = np.where(gc >= 0, R[name][np.maximum(gc, 0), j], np.nan)
            im = ax[k, i].imshow(img.T, origin="lower", cmap="RdBu_r", vmin=-lim_c, vmax=lim_c,
                                 extent=(gu[0] - 0.08, gu[-1] + 0.08, gv[0] - 0.08, gv[-1] + 0.08))
            ax[k, i].set_title(f"{name} (ρ = {rho:g}): r at λ = {lv:g}", fontsize=8)
            fig.colorbar(im, ax=ax[k, i], shrink=0.8)
    fig.savefig(fig_p / "d3-sweep-r-maps.png", dpi=70)
    plt.close(fig)
    print(json.dumps({n: res["Runs"][n]["Echo3"]["All"] for n, _ in runs}), res["D0NoWarpEcho3"]["All"])


if __name__ == "__main__":
    main(sys.argv[1:])
