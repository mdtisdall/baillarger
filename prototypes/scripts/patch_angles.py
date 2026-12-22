"""Work item 6 of docs/plans/patch-outside-in.md: the direction of the columns
against the layers ("The direction's checks" of D3), with the arrival angle at
the grey-to-white edge from a plane fitted in 3D. No fit.

    patch_angles.py ITEM1 ITEM2 FIELDS SURF ORIENT NOISE OUT_DIR CAND [CAND ...]

ITEM1/box: the crop set. ITEM2/box/SURF: the outer surface. FIELDS/SURF/box/
<cand>: each field with its columns/columns.npz (patch_columns.py's default
columns); the first CAND is the reference for the sulcus group (D0). ORIENT:
the data normal n̂ and c (orient-wO.npz).

- The edge of a column is its contrast edge (patch_tau_measures.
  contrast_edge); its point and the column's tangent there are
  patch_d3_rounds.Field's (tangent over u ± 0.08).
- The arrival angle: the acute angle between that tangent and the normal of
  the least-squares plane through the edge points of the columns within
  PLANE_MM of the column's own edge point in 3D (at least 5 points). Two
  radii: 1.0 mm (the measure) and 0.5 mm. The angle between the two normals
  at the same column is how uncertain the normal is; the points' distance from
  the plane says whether they are a sheet at all (on a sharp crown the edge
  points of both sides can be within the radius).
- The angle to n̂ by depth: at every sample of a column from the surface to
  its edge, the acute angle between the step and n̂ of the nearest voxel,
  where c >= 0.3, by band of u.
- Groups: the disc, the sulcus tenth (patch_d4_measures.sulcus_columns: the
  tenth of the columns with the strongest curvature of a sulcus bottom's
  sign) and the rest. On a patch without a sulcus the "sulcus" tenth is only
  the least convex tenth: the curvature's own range is reported.

Writes OUT_DIR/angles.json, angles.npz (per column) and map-arrival.png.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from scipy.spatial import cKDTree

import patch_d3_rounds as RD
import patch_d4_measures as DM
import patch_tau_measures as TM
from baillarger.orient_noise import read_noise

PLANE_MM = (1.0, 0.5)
MIN_POINTS = 5
C_MIN = 0.3
BANDS = ((0.08, 0.8), (0.8, 1.6), (1.6, 2.4), (2.4, np.inf))
Q = (5, 50, 95)


def acute(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The acute angle (degrees) between vectors along the last axis."""
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.abs((a * b).sum(-1)) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
    out: np.ndarray = np.degrees(np.arccos(np.clip(c, 0, 1)))
    return out


def plane_normals(P: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Per point, the unit normal of the least-squares plane through the points
    within radius of it (3D), and (n, 2) how far the points are from a flat
    sheet: their RMS distance from the plane (mm), and that over their RMS
    extent along the plane's shorter axis (near 0: a sheet; near 1: the plane's
    normal is not determined). NaN with fewer than MIN_POINTS."""
    out = np.full_like(P, np.nan)
    flat = np.full((len(P), 2), np.nan)
    fin = np.flatnonzero(np.isfinite(P).all(1))
    X = P[fin]
    for c, js in zip(fin, cKDTree(X).query_ball_point(X, radius), strict=True):
        if len(js) >= MIN_POINTS:
            q = X[js] - X[js].mean(0)
            w, v = np.linalg.eigh(q.T @ q / len(js))
            out[c] = v[:, 0]
            sd = np.sqrt(np.maximum(w, 0))
            flat[c] = sd[0], sd[0] / max(sd[1], 1e-12)
    return out, flat


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("item1", "item2", "fields"):
        ap.add_argument(x, type=Path)
    ap.add_argument("surf")
    for x in ("orient", "noise", "out"):
        ap.add_argument(x, type=Path)
    ap.add_argument("cands", nargs="+")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ctx = TM.BoxCtx("box", a.item1, a.item2, a.fields, a.surf)
    s = TM.SL.read_surface(a.item2 / "box" / a.surf, ctx.box)
    A, b = ctx.surf.to_mm_A, ctx.surf.to_mm_b
    if not np.allclose(A, np.diag(np.diag(A))) or (np.diag(A) <= 0).any():
        raise SystemExit("the affine is not diagonal and positive: n̂ is in voxel axes")
    sigma = np.asarray(read_noise(a.noise).sigma, np.float64)
    with np.load(a.orient) as z:
        n_hat, c_hat = z["n"], z["c"]
    rec: dict[str, Any] = {"Fields": {}}
    per: dict[str, np.ndarray] = {}
    groups: dict[str, np.ndarray] = {}
    for cand in a.cands:
        d = a.fields / a.surf / "box" / cand
        with np.load(d / "columns" / "columns.npz") as z:
            cols = {k: z[k] for k in z.files}
        ef = a.out / f"edge-{cand}.npz"
        np.savez(ef, **TM.contrast_edge(cols, sigma)[1])
        f = RD.Field(d, ef, A, b)
        if not groups:
            sul, info, sH = DM.sulcus_columns(ctx, s, f)
            groups = {"all": np.ones(len(sul), bool), "sulcus": sul, "rest": ~sul}
            rec["Sulcus"] = dict(info, SignedCurvature_p5_p50_p90_p95=RD.pq(sH, (5, 50, 90, 95)))
            per.update(uv=np.asarray(cols["uv"]), sulcus=sul)
            grid = tuple(np.asarray(cols[k]) for k in ("grid_u", "grid_v", "grid_col"))
        E, T = f.at(f.edge), f.tangent(f.edge)
        fits = {r: plane_normals(E, r) for r in PLANE_MM}
        nr = {r: v[0] for r, v in fits.items()}
        fl = fits[1.0][1]
        arr = {r: acute(T, nr[r]) for r in PLANE_MM}
        step = np.diff(f.p, axis=1)
        mid = 0.5 * (f.p[:, 1:] + f.p[:, :-1])
        um = 0.5 * (f.u[:, 1:] + f.u[:, :-1])
        ok = np.isfinite(um) & (um <= f.edge[:, None])
        ijk = np.rint((np.nan_to_num(mid) - b) / np.diag(A)).astype(np.int64)
        ok &= ((ijk >= 0) & (ijk < np.asarray(ctx.box.shape))).all(-1)
        t = tuple(np.moveaxis(np.where(ok[..., None], ijk, 0), -1, 0))
        ok &= c_hat[t] >= C_MIN
        th = np.where(ok, acute(step, n_hat[t].astype(np.float64)), np.nan)
        r_: dict[str, Any] = dict(
            Edges=int(np.isfinite(f.edge).sum()),
            NormalVsNormal_p50_p90=RD.by_group(lambda m, x=acute(nr[1.0], nr[0.5]): RD.pq(x[m], (50, 90)), groups),
            PlaneRMSmm=RD.by_group(lambda m, x=fl[:, 0]: RD.pq(x[m], Q), groups),
            PlaneRMSOverExtent=RD.by_group(lambda m, x=fl[:, 1]: RD.pq(x[m], Q), groups),
            ToNByBand={f"{lo:g}-{'edge' if np.isinf(hi) else f'{hi:g}'}":
                       RD.by_group(lambda m, w=(um >= lo) & (um < hi): RD.pq(th[w & m[:, None]], Q), groups)
                       for lo, hi in BANDS})
        for r in PLANE_MM:
            r_[f"Arrival{r:g}mm"] = RD.by_group(lambda m, x=arr[r]: RD.pq(x[m], Q), groups)
        rec["Fields"][cand] = r_
        per[f"flat_{cand}"] = fl.astype(np.float32)
        per[f"arrival_{cand}"] = arr[1.0].astype(np.float32)
        print(cand, r_["Arrival1mm"], flush=True)
    (a.out / "angles.json").write_text(json.dumps(rec, indent=1))
    np.savez_compressed(a.out / "angles.npz", **per)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gu, gv, gc = grid
    fig, ax = plt.subplots(1, len(a.cands), figsize=(4.6 * len(a.cands), 4.4), constrained_layout=True, squeeze=False)
    for q, cand in zip(ax[0], a.cands, strict=True):
        im = np.where(gc >= 0, per[f"arrival_{cand}"][np.maximum(gc, 0)], np.nan)
        h = q.imshow(im.T, origin="lower", extent=(gu[0], gu[-1], gv[0], gv[-1]), vmin=0, vmax=40, cmap="viridis")
        q.set_title(cand, fontsize=9)
        q.set_xlabel("u (mm)")
        q.set_ylabel("v (mm)")
    fig.colorbar(h, ax=ax[0], label="degrees")
    fig.suptitle("arrival angle at the contrast edge, plane of the edge points within 1.0 mm in 3D", fontsize=10)
    fig.savefig(a.out / "map-arrival.png", dpi=90)


if __name__ == "__main__":
    main()
