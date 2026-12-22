"""Work item 5 of docs/plans/patch-outside-in.md, D4's opening check: the raw
step of the first data form on a start field against D3's one-pass
correction, before any solver.

    patch_d4_check.py BOX_DIR START_DIR D3_DIR FIT_DIR NOISE_JSON OUT_DIR
        [--columns-suffix=-u0]

START_DIR: the start field (tau.nii.gz) and its columns
(columns-end4.4<suffix>/columns.npz). D3_DIR: D3's one pass written back by
patch_d3_write2.py (tau.nii.gz, run.json with SigmaVoxels). FIT_DIR: the fit
that D3_DIR wrote back (horizons.npz).

The raw step (patch_d4_lib): per voxel of the domain, per feature,
(I − f_x(τ)) / f_x'(τ) with the weight f_x'² / σ², and over the two features
their weighted mean with the summed weight. No regularity, no solve.

D3's correction: τ(D3_DIR) − τ(START_DIR) on the grid. The same voxels: the
domain's voxels with a raw step where D3's second write-back was measured
from column samples (its smoothed splat weight ≥ patch_d3_lib.W2_MIN_WEIGHT,
recomputed here as patch_d3_write2.py does), not filled harmonically.

Written to OUT_DIR:
- run.json: the counts and every table below.
- check.md: the tables.
- raw_step.nii.gz, raw_weight.nii.gz, d3_correction.nii.gz, measured.nii.gz.
- check-maps.png: on the start field's flat grid, at the coordinates
  MAP_DEPTHS (each grid cell's column, its sample at that u): D3's
  correction (trilinear); D3's correction less its mean over the domain's
  voxels within the profile's radius ("local": what a voxel has against the
  voxels that its profile is made of); the raw step at the sample's nearest voxel; the
  raw step as the weighted mean (weights f'²/σ²) over the flat-grid cells
  within MAP_DISC_MM (a reading aid: one voxel's raw step has the noise
  σ / |f'|); log10 of the weight.
- check-profiles.png: the mean over the compared voxels of the local
  profile at each node, ± its SD over those voxels, per feature.
- check-scatter.png: the disc-mean raw step against D3's correction at the
  flat grid's cells, per map depth.

Tables, by band of the start coordinate (patch_d3_diag.BANDS) and over all:
the voxels, the share of the weight, the SD of D3's correction, the weighted
mean and SD of the raw step, its unweighted percentiles, the weighted
correlation of the raw step with D3's correction (both features together
and each alone), the weighted slope of the raw step on D3's correction and
of D3's correction on the raw step, and the weighted share of voxels where
the two have the same sign; and the correlation and slope against the
"local" part of D3's correction. Per map depth: the correlation and slope of the
disc-mean map with D3's map over the grid's cells.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from scipy.ndimage import convolve, gaussian_filter

import patch_d3_lib as DL
import patch_d4_lib as D4
import patch_lib as PL
import patch_tau_lib as TL
from patch_d3_diag import BANDS

MAP_DEPTHS = (1.2, 2.0, 2.8)
MAP_DISC_MM = 0.5
MAP_RANGE = 0.4


def wstats(s: np.ndarray, c: np.ndarray, w: np.ndarray) -> dict[str, Any]:
    """Weighted correlation and slopes of s (raw step) and c (D3)."""
    ok = np.isfinite(s) & np.isfinite(c) & (w > 0)
    if ok.sum() < 3:
        return dict(n=int(ok.sum()))
    s, c, w = s[ok], c[ok], w[ok]
    W = w.sum()
    ms, mc = (w * s).sum() / W, (w * c).sum() / W
    vs, vc = (w * (s - ms) ** 2).sum() / W, (w * (c - mc) ** 2).sum() / W
    cov = (w * (s - ms) * (c - mc)).sum() / W
    r4 = lambda x: round(float(x), 4)  # noqa: E731
    return dict(n=int(ok.sum()), wmean_raw=r4(ms), wsd_raw=r4(np.sqrt(vs)), wmean_d3=r4(mc), wsd_d3=r4(np.sqrt(vc)),
                corr=r4(cov / np.sqrt(vs * vc)) if vs > 0 and vc > 0 else None,
                slope_raw_on_d3=r4(cov / vc) if vc > 0 else None,
                slope_d3_on_raw=r4(cov / vs) if vs > 0 else None,
                same_sign_wshare=r4((w * (np.sign(s) == np.sign(c))).sum() / W))


def disc_kernel(step: float, radius: float) -> np.ndarray:
    r = int(np.floor(radius / step + 1e-9))
    a = np.arange(-r, r + 1) * step
    k: np.ndarray = (np.hypot(*np.meshgrid(a, a, indexing="ij")) <= radius + 1e-9).astype(np.float64)
    return k


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("box_dir", "start_dir", "d3_dir", "fit_dir", "noise", "out_dir"):
        ap.add_argument(x, type=Path)
    ap.add_argument("--columns-suffix", default="")
    a = ap.parse_args()
    from baillarger.orient_noise import read_noise

    run = PL.Run(a.out_dir, dict(Start=str(a.start_dir), D3=str(a.d3_dir), Fit=str(a.fit_dir),
                                 RadiusMm=D4.RADIUS_MM, Bin=D4.BIN, EndDepth=D4.END_DEPTH,
                                 FeatureEchoes=[e + 1 for e in D4.FEATURE_ECHOES],
                                 MapDepths=list(MAP_DEPTHS), MapDiscMm=MAP_DISC_MM))
    box = PL.load_box(a.box_dir)
    sigma = read_noise(a.noise).sigma
    tstart = TL.read_field(a.start_dir, TL.TAU).astype(np.float64)
    td3 = TL.read_field(a.d3_dir, TL.TAU).astype(np.float64)
    dom = D4.domain_of(tstart)
    n = int(dom.sum())
    F, var, sds, fok = D4.features(box.echoes, dom, sigma)
    run.note(f"domain: {n:,} voxels; feature echoes not finite or not positive at {int((~fok).sum()):,}; "
             f"feature SDs {[round(s, 4) for s in sds]}; thermal σ {[float(x) for x in sigma]}")

    # the voxels where D3's second write-back was measured
    cols = DL.load_columns(a.start_dir, suffix=a.columns_suffix)
    with np.load(a.fit_dir / "horizons.npz") as h:
        z, lam = h["z"], h["tau"]
    delta_s = cols.u[None] - DL.levels_of(z, lam, cols.u)
    sig_w = float(json.loads((a.d3_dir / "run.json").read_text())["Settings"]["SigmaVoxels"])
    _, den = DL.splat_sums(cols.xyz, delta_s, box.shape)
    measured = np.isfinite(tstart) & (gaussian_filter(den, sig_w) >= DL.W2_MIN_WEIGHT)
    meas = measured[dom]
    c_grid = td3 - tstart
    c = c_grid[dom]
    u = -tstart[dom]
    # D3's correction less its mean over the profile's own neighbourhood (the
    # domain's voxels within RADIUS_MM): the part that a voxel has against the
    # voxels its local profile is made of
    ball = D4.Ball(box.shape, box.vox, D4.RADIUS_MM)
    cf = np.isfinite(c_grid) & dom
    with np.errstate(invalid="ignore", divide="ignore"):
        cbar = ball.sum(np.where(cf, c_grid, 0.0)) / np.maximum(ball.sum(cf.astype(np.float64)), 1e-9)
    chp_grid = np.where(cf, c_grid - cbar, np.nan)
    chp = chp_grid[dom]

    prof = D4.local_profiles(F, fok, tstart, dom, box.vox, over=fok & meas)
    rs = D4.raw_step(F, var, fok, prof)
    cmp_ = meas & rs.ok & np.isfinite(rs.step) & np.isfinite(c)
    run.count(DomainVoxels=n, BallVoxels=prof.ball_voxels, FeatureSDs=sds, ThermalSigma=[float(x) for x in sigma],
              D3MeasuredVoxels=int(measured.sum()), D3MeasuredInDomain=int(meas.sum()),
              VoxelsWithoutProfile=int((fok & ~rs.ok).sum()), VoxelsWithZeroWeight=int((rs.ok & ~(rs.w > 0)).sum()),
              ComparedVoxels=int(cmp_.sum()),
              Support_p5_p50_p95=[round(float(v), 2) for v in np.percentile(prof.support[cmp_], [5, 50, 95])])

    def grid(x: np.ndarray) -> np.ndarray:
        g = np.full(box.shape, np.nan)
        g[dom] = x
        return g

    step_g, w_g, num_g = grid(rs.step), grid(np.where(rs.ok, rs.w, np.nan)), grid(np.where(rs.ok, rs.num, np.nan))
    TL.write_field(a.out_dir, "raw_step.nii.gz", step_g, box)
    TL.write_field(a.out_dir, "raw_weight.nii.gz", w_g, box)
    TL.write_field(a.out_dir, "d3_correction.nii.gz", np.where(dom, c_grid, np.nan), box)
    box.save(a.out_dir / "measured.nii.gz", measured & dom, np.uint8)

    # ---- tables by band
    wtot = float(rs.w[cmp_].sum())
    rows: dict[str, Any] = {}
    for lo, hi in (*BANDS, (0.0, D4.END_DEPTH + 1e-9)):
        m = cmp_ & (u >= lo) & (u < hi)
        name = "all" if lo == 0.0 else f"{lo:g}-{hi:g}"
        rec = wstats(rs.step[m], c[m], rs.w[m])
        hp = wstats(rs.step[m], chp[m], rs.w[m])
        rec["local"] = dict(sd=round(float(np.std(chp[m])), 4) if m.any() else None, corr=hp.get("corr"),
                            slope_raw_on_d3=hp.get("slope_raw_on_d3"), same_sign_wshare=hp.get("same_sign_wshare"))
        rec["weight_share"] = round(float(rs.w[m].sum() / wtot), 4)
        rec["sd_d3"] = round(float(np.std(c[m])), 4) if m.any() else None
        rec["raw_p5_p50_p95"] = [round(float(v), 3) for v in np.percentile(rs.step[m], [5, 50, 95])] if m.any() else None
        rec["abs_fprime_p50"] = [round(float(np.median(np.abs(prof.dfdtau[i][m]))), 4) for i in range(F.shape[0])]
        rec["noise_step_p50"] = [round(float(np.median(np.sqrt(var[i][m]) / np.maximum(np.abs(prof.dfdtau[i][m]), 1e-12))), 3)
                                 for i in range(F.shape[0])]
        for i, e in enumerate(D4.FEATURE_ECHOES):
            mi = m & np.isfinite(rs.step_f[i])
            rec[f"echo{e + 1}"] = {k: v for k, v in wstats(rs.step_f[i][mi], c[mi], rs.w_f[i][mi]).items()
                                   if k in ("corr", "slope_raw_on_d3", "slope_d3_on_raw")}
        rows[name] = rec

    # ---- flat maps
    gc = np.asarray(cols.raw["grid_col"], np.int64)
    gu, gv = np.asarray(cols.raw["grid_u"]), np.asarray(cols.raw["grid_v"])
    okc = gc >= 0
    kern = disc_kernel(float(gu[1] - gu[0]), MAP_DISC_MM)
    maps: dict[str, dict[str, np.ndarray]] = {}
    map_rows: dict[str, Any] = {}
    for dp in MAP_DEPTHS:
        k = int(np.argmin(np.abs(cols.u - dp)))
        xyz = cols.xyz[:, k].astype(np.float64)
        has = np.isfinite(xyz).all(1)
        d3c = DL.trilinear(np.where(measured & dom, c_grid, np.nan), xyz)
        d3l = DL.trilinear(np.where(measured & dom, chp_grid, np.nan), xyz)
        nn = np.where(has[:, None], np.rint(np.nan_to_num(xyz)), 0).astype(np.int64)
        nn = np.clip(nn, 0, np.asarray(box.shape) - 1)
        pick = lambda g: np.where(has, g[tuple(nn.T)], np.nan)  # noqa: E731,B023
        st, ww, nm = pick(step_g), pick(w_g), pick(num_g)

        def flat(x: np.ndarray) -> np.ndarray:
            o = np.full(gc.shape, np.nan)
            o[okc] = x[gc[okc]]
            return o

        Wm, Nm = flat(ww), flat(nm)
        good = np.isfinite(Wm) & np.isfinite(Nm)
        ws = convolve(np.where(good, Wm, 0.0), kern, mode="constant")
        ns = convolve(np.where(good, Nm, 0.0), kern, mode="constant")
        with np.errstate(invalid="ignore", divide="ignore"):
            disc = np.where(okc & (ws > 0), ns / ws, np.nan)
        maps[f"{dp:g}"] = dict(d3=flat(d3c), d3l=flat(d3l), raw=flat(st), disc=disc, w=Wm)
        rec = wstats(disc.ravel(), flat(d3c).ravel(), np.ones(disc.size))
        rec_w = wstats(disc.ravel(), flat(d3c).ravel(), np.nan_to_num(ws).ravel())
        rec_l = wstats(disc.ravel(), flat(d3l).ravel(), np.ones(disc.size))
        map_rows[f"{dp:g}"] = dict(u_sample=round(float(cols.u[k]), 3), cells=rec.get("n"),
                                   corr=rec.get("corr"), slope_raw_on_d3=rec.get("slope_raw_on_d3"),
                                   sd_disc=rec.get("wsd_raw"), sd_d3=rec.get("wsd_d3"),
                                   sd_d3_local=rec_l.get("wsd_d3"), corr_local=rec_l.get("corr"),
                                   slope_raw_on_d3_local=rec_l.get("slope_raw_on_d3"),
                                   corr_weighted=rec_w.get("corr"), slope_raw_on_d3_weighted=rec_w.get("slope_raw_on_d3"))
    run.count(Bands=rows, Maps=map_rows,
              NodeProfiles=dict(u=[round(float(x), 2) for x in prof.nodes],
                                mean=np.round(prof.node_mean, 4), sd=np.round(prof.node_sd, 4), n=prof.node_n))

    # ---- check.md
    L = ["# D4 opening check: the first form's raw step against D3's one pass", "",
         f"Start {a.start_dir.name}, D3 {a.d3_dir.name}. Domain {n:,} voxels; compared {int(cmp_.sum()):,} "
         f"(D3 measured, a raw step exists). Ball {prof.ball_voxels} voxels; support at a voxel's own τ "
         f"p5/p50/p95 {run.rec['Counts']['Support_p5_p50_p95']}.", "",
         "| band (u) | voxels | weight share | SD D3 | raw wmean | raw wSD | raw p5/p50/p95 | corr | slope raw on D3 | "
         "slope D3 on raw | same sign | corr e1 / e2 | ǀf'ǀ p50 e1/e2 | σ/ǀf'ǀ p50 e1/e2 | SD D3 local | corr local | "
         "slope raw on D3 local |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in rows.items():
        if r.get("n", 0) < 3:
            L.append(f"| {name} | {r.get('n', 0)} |" + " – |" * 15)
            continue
        L.append(f"| {name} | {r['n']:,} | {r['weight_share']} | {r['sd_d3']} | {r['wmean_raw']} | {r['wsd_raw']} | "
                 f"{'/'.join(str(v) for v in r['raw_p5_p50_p95'])} | {r['corr']} | {r['slope_raw_on_d3']} | "
                 f"{r['slope_d3_on_raw']} | {r['same_sign_wshare']} | {r['echo1'].get('corr')} / {r['echo2'].get('corr')} | "
                 f"{r['abs_fprime_p50'][0]}/{r['abs_fprime_p50'][1]} | {r['noise_step_p50'][0]}/{r['noise_step_p50'][1]} | "
                 f"{r['local']['sd']} | {r['local']['corr']} | {r['local']['slope_raw_on_d3']} |")
    L += ["", f"Flat maps (disc mean over {MAP_DISC_MM} mm against D3's map, over the grid's cells):", "",
          "| u | cells | corr | slope raw on D3 | SD disc mean | SD D3 | corr (weighted) | slope (weighted) | "
          "SD D3 local | corr local | slope raw on D3 local |",
          "|---|---|---|---|---|---|---|---|---|---|---|",
          ]
    for name, r in map_rows.items():
        L.append(f"| {name} | {r['cells']} | {r['corr']} | {r['slope_raw_on_d3']} | {r['sd_disc']} | {r['sd_d3']} | "
                 f"{r['corr_weighted']} | {r['slope_raw_on_d3_weighted']} | {r['sd_d3_local']} | {r['corr_local']} | "
                 f"{r['slope_raw_on_d3_local']} |")
    L += ["", "\"local\": D3's correction less its mean over the domain's voxels within the profile's radius "
          f"({D4.RADIUS_MM} mm)."]
    (a.out_dir / "check.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    # ---- figures
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ext = (float(gu[0]), float(gu[-1]), float(gv[0]), float(gv[-1]))
    fig, axs = plt.subplots(5, len(MAP_DEPTHS), figsize=(5 * len(MAP_DEPTHS), 24))
    names = (("d3", "D3's correction (τ_D3 − τ_start)"),
             ("d3l", f"D3's correction less its {D4.RADIUS_MM:g} mm ball mean"), ("raw", "raw step, nearest voxel"),
             ("disc", f"raw step, weighted mean within {MAP_DISC_MM} mm"), ("w", "log10 weight Σ f'²/σ²"))
    for j, dp in enumerate(MAP_DEPTHS):
        for i, (key, lab) in enumerate(names):
            m = maps[f"{dp:g}"][key]
            if key == "w":
                with np.errstate(invalid="ignore", divide="ignore"):
                    im = axs[i, j].imshow(np.log10(m).T, origin="lower", cmap="viridis", extent=ext)
            else:
                im = axs[i, j].imshow(m.T, origin="lower", cmap="RdBu_r", vmin=-MAP_RANGE, vmax=MAP_RANGE, extent=ext)
            axs[i, j].set_title(f"{lab}, u = {dp}", fontsize=9)
            fig.colorbar(im, ax=axs[i, j], shrink=0.8)
    fig.suptitle(f"D4 opening check on {a.start_dir.name}: flat grid of the start field's columns; "
                 f"colour range ± {MAP_RANGE} (τ units, + = shallower)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(a.out_dir / "check-maps.png", dpi=70)
    plt.close(fig)

    fig, axs = plt.subplots(1, F.shape[0], figsize=(7 * F.shape[0], 4.5), squeeze=False)
    for i, e in enumerate(D4.FEATURE_ECHOES):
        p = axs[0, i]
        p.plot(prof.nodes, prof.node_mean[i], "k-")
        p.fill_between(prof.nodes, prof.node_mean[i] - prof.node_sd[i], prof.node_mean[i] + prof.node_sd[i], alpha=0.3)
        p.set_xlabel("u = −τ_start")
        p.set_title(f"echo {e + 1} feature: local profile at each node, mean ± SD over the compared voxels", fontsize=9)
    fig.tight_layout()
    fig.savefig(a.out_dir / "check-profiles.png", dpi=70)
    plt.close(fig)

    fig, axs = plt.subplots(1, len(MAP_DEPTHS), figsize=(5 * len(MAP_DEPTHS), 4.8), squeeze=False)
    for j, dp in enumerate(MAP_DEPTHS):
        mm = maps[f"{dp:g}"]
        okm = np.isfinite(mm["d3"]) & np.isfinite(mm["disc"])
        p = axs[0, j]
        p.plot(mm["d3"][okm], mm["disc"][okm], ".", ms=2, alpha=0.4)
        lim = MAP_RANGE * 1.5
        p.plot([-lim, lim], [-lim, lim], "k:", lw=0.8)
        p.set_xlim(-lim, lim)
        p.set_ylim(-lim, lim)
        p.set_xlabel("D3's correction")
        p.set_ylabel(f"raw step, disc mean {MAP_DISC_MM} mm")
        p.set_title(f"u = {dp}: corr {map_rows[f'{dp:g}']['corr']}", fontsize=9)
    fig.tight_layout()
    fig.savefig(a.out_dir / "check-scatter.png", dpi=70)
    plt.close(fig)
    run.done()


if __name__ == "__main__":
    main()
