"""Work item 4 of docs/plans/patch-outside-in.md, step I2: the dark band's
level spread by echo, and re-detected after the warp. No fit.

    patch_d3_band_echo.py START_DIR D0_COLUMNS RUNS_ROOT OUT_DIR --runs NAME,... [--columns-suffix=-u0]

The dark band of item 3 (patch_tau_measures.darkest_band) is found once,
before any warp, on D0_COLUMNS: trend-removed echo 3 on the depth fraction
f = u / depth_wm, a 0.5 mm tangential box mean, the deepest interior minimum
of the pooled profile, then per column the deepest interior minimum within
0.6 mm of path of the pooled minimum's depth. Its depth u_band is fixed; a
warp only maps it to a level (flatten.tau_of).

A (the fixed band, by echo): the same function with echo 1 or 2 in the
place of echo 3; u_band mapped through each run; the level SD.

B (re-detected after the warp): the same steps on the run's levels λ: each
column's trend-removed echo sampled at its horizons z(λ) (linear in u, from
the start dir's columns) and, as in item 3, only from the start to the
column's WM-label entry (u ≤ depth_wm; NaN beyond), the box mean over the flat map, the deepest
interior minimum of the pooled profile, per column the deepest
interior minimum within 0.6 of it in λ; the SD of that λ. "none" is the
identity warp (z = λ). After a warp the deepest pooled minimum can lie near
the WM entry instead of at the band, so a second variant ("Near") takes the
pooled interior minimum nearest λ = NEAR (the no-warp one) instead of the
deepest; the rest is the same.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

import patch_d3_lib as DL
import patch_tau_measures as TM
from patch_d3_smooth_report import level_of

#: the no-warp pooled minimum of echo 3 (λ = u), for the "near" variant
NEAR = 1.52


def spread(x: np.ndarray) -> dict[str, Any]:
    ok = np.isfinite(x)
    return dict(n=int(ok.sum()), SD=round(float(np.std(x[ok])), 4),
                p5_p50_p95=[round(float(v), 4) for v in np.percentile(x[ok], [5, 50, 95])])


def redetect(P: np.ndarray, lam: np.ndarray, W: Any, near: float | None = None
             ) -> tuple[np.ndarray, float | None, list[float]]:
    fin = np.isfinite(P)
    with np.errstate(invalid="ignore", divide="ignore"):
        S = (W @ np.where(fin, P, 0.0)) / (W @ fin.astype(float))
    pooled = np.nanmean(P, axis=0)
    mins = TM.interior_minima(pooled)
    out = np.full(len(P), np.nan)
    if not len(mins):
        return out, None, []
    ks = int(mins[np.argmin(pooled[mins])] if near is None else mins[np.argmin(np.abs(lam[mins] - near))])
    for c in range(len(P)):
        cand = TM.interior_minima(S[c])
        cand = cand[np.abs(lam[cand] - lam[ks]) <= TM.WINDOW_MM]
        if len(cand):
            out[c] = lam[int(cand[np.argmin(S[c][cand])])]
    return out, float(lam[ks]), [round(float(lam[k]), 3) for k in mins]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("start_dir", "d0_columns", "root", "out_dir"):
        ap.add_argument(x, type=Path)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--columns-suffix", default="")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    cols = DL.load_columns(a.start_dir, suffix=a.columns_suffix)
    zc = cols.raw
    u_all = np.asarray(zc["u_coord"], np.float64)
    dt = np.asarray(zc["unfold_dt"], np.float64)
    dwm = np.asarray(zc["depth_wm"], np.float64)
    z3 = dict(np.load(a.d0_columns))
    v3 = np.asarray(z3["vertex"], np.int64)
    idx = {int(v): i for i, v in enumerate(v3)}
    m3 = np.array([idx.get(int(v), -1) for v in cols.vertex])
    H = np.zeros(int(max(v3.max(), cols.vertex.max())) + 1)
    fixed: dict[int, np.ndarray] = {}
    detect: dict[str, Any] = {}
    for e in range(3):
        zz = dict(z3)
        zz["unfold_f_dt"] = np.repeat(np.asarray(z3["unfold_f_dt"])[..., e:e + 1], 3, axis=-1)
        rec, fmin, _ = TM.darkest_band(zz, H)
        b = fmin * np.asarray(z3["depth_wm"], np.float64)
        fixed[e] = np.where(m3 >= 0, b[np.maximum(m3, 0)], np.nan)
        detect[f"echo{e + 1}"] = {k: rec.get(k) for k in ("PooledInteriorMinimum", "ColumnsWithMinimum",
                                                         "MinimumFraction_Q1_Median_Q3")}
    W = TM.neighbours(cols.uv, TM.SMOOTH_MM)
    runs = ["none"] + a.runs.split(",")
    res: dict[str, Any] = dict(ItemThreeDetection=detect, Runs={}, DepthWM=spread(dwm))
    print(detect, res["DepthWM"], flush=True)
    for name in runs:
        if name == "none":
            tau = cols.u
            z = np.broadcast_to(tau[None], (len(cols.vertex), len(tau))).copy()
        else:
            with np.load(a.root / name / "horizons.npz") as h:
                z, tau = h["z"], h["tau"]
        r: dict[str, Any] = {}
        for e in range(3):
            lv = fixed[e] if name == "none" else level_of(fixed[e], z, tau)
            r[f"FixedEcho{e + 1}"] = spread(lv)
            P = np.full(z.shape, np.nan)
            for c in range(len(z)):
                y = dt[c, :, e]
                ok = np.isfinite(y)
                if ok.sum() >= 2:
                    P[c] = np.interp(z[c], u_all[ok], y[ok], left=np.nan, right=np.nan)
                    P[c, ~(z[c] <= dwm[c])] = np.nan
            lam_b, pool, allm = redetect(P, tau, W)
            r[f"RedetectedEcho{e + 1}"] = dict(PooledMinimumLevel=pool, PooledMinima=allm, **spread(lam_b))
            lam_n, pool_n, _ = redetect(P, tau, W, near=NEAR)
            r[f"RedetectedNearEcho{e + 1}"] = dict(PooledMinimumLevel=pool_n, **spread(lam_n))
        res["Runs"][name] = r
        print(name, {k: (v["SD"], v.get("PooledMinimumLevel"), v.get("PooledMinima")) for k, v in r.items()},
              flush=True)
    (a.out_dir / "band_echo.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
