"""Work item 3 of docs/plans/patch-outside-in.md: the views and measures for τ
("Step 2: τ", "Columns and the unfolded volume", "Views and measures for τ").

    patch_tau_measures.py ITEM1_DIR ITEM2_DIR ITEM3_SURF_DIR SURF_NAME NOISE_JSON [EXTRA_CANDS]

EXTRA_CANDS (work item 4): a comma-separated list of further candidates
(for example D3 fields written back) appended to the list below; they take
the next code letters in their order (letters fifteen on).

ITEM1_DIR: item-1 (the boxes, <box>/patch.nii.gz). ITEM2_DIR: item-2 (the
surface SURF_NAME of each box at <box>/<SURF_NAME>). ITEM3_SURF_DIR:
item-3/<SURF_NAME>, with <box>/<cand>/{tau,fraction}.nii.gz, run.json and
columns/columns.npz (patch_columns.py), and item-3/<box>/orient.npz (n, c).
NOISE_JSON: the orient noise file (orient-noise/1); its ThermalSigma per echo
is the noise of the contrast edge's echo choice.

Writes ITEM3_SURF_DIR/measures/: key.json (code letter -> candidate),
measures.json, measures.md (tables; letters and names), run.json, and
figures/ named by code letter only.

Readings (literal; stated here, in run.json and in measures.md):
- Candidates: D0, R1, R2, D1-r1, D1-r3, D2a, D2b, D2c, D2c-fromD1, then the
  wider data normal's D1-r3-w12, D2a-w12, D2b-w12, D2c-w12, D2a-wO, on the boxes
  "box" and "large". A missing file is listed, never filled in. Code letters:
  numpy default_rng(20261217) permutes A..Z; the first nine letters go to the
  candidates in the order above (the first nine keep their letters; the
  five later ones take letters ten to fourteen), so a letter does not depend on which
  candidates exist.
- "τ candidates" (the plan's D0, D1, D2): every candidate whose columns have
  kind "tau" (D0, D1-r1, D1-r3, D2a, D2b, D2c, D2c-fromD1). R1 and R2 have kind
  "fraction".
- The fraction coordinate: τ candidates use unfold_f / unfold_f_dt on f_steps
  (depth over the depth at the WM event); R1 and R2 use unfold / unfold_dt on
  their own u_coord. Columns with no WM event have no fraction profile (NaN)
  and drop out of every fraction measure; their count is given.
- Trend removed = the columns file's *_dt arrays (log echo − orient level).
- Explained variance: 1 − W / V over all finite (column, sample) pairs of
  the patch's columns (every column of the columns file: one per vertex of the
  surface's disc), V their variance. Two readings of "mean variance within a
  bin" are given: EV (W = the plain mean over bins with ≥ 2 samples of the
  within-bin variance, the literal reading) and EVp (W = the pooled
  within-bin variance, count-weighted). Fraction: 40 equal bins on [0, 1].
  Depth (τ candidates): bins of 0.08 mm from 0, samples with depth ≤ the
  column's depth at the WM event; columns without an event are left out.
  Given for echoes 1–3, trend removed and raw.
- Non-monotone columns (columns file): "to WM" (NonMonotoneToWM, the file's
  monotone: depth decreases between the start and the WM event, the whole
  column without one) and "full path" (NonMonotoneFullPath, every step, also
  past the WM event; the count of the first runs). Starts: columns whose start
  moved inward (start_moved) and columns with no valid start (start_shift_mm
  NaN).
- The contrast edge (columns that have a WM event). The columns file's
  entry_echoes: raw echoes at path offsets from the WM-label entry (step
  0.04 mm). Mean profile, per echo: the median over the columns at each
  offset from −1.0 to +1.0 mm; plateaus: the median of that profile over
  offsets ≤ −0.6 mm (GM side) and ≥ +0.6 mm (WM side); scaled as (p − GM) /
  (WM − GM); the half-level offset and the 10–90 width (s(0.9) − s(0.1)) are
  first crossings scanning the offset upward from −1.0 (as item 2's edge
  profile). Contrast = WM − GM; contrast to noise = |contrast| / ThermalSigma
  of the echo. The echo used per column is the one with the largest contrast to
  noise. Per column: every crossing of that echo's raw samples through the
  half level (GM + WM) / 2 between two consecutive finite samples within
  ± 0.6 mm of the entry (a sign change of p − half, or a sample equal to it),
  linear between the samples; the edge is the crossing nearest the entry.
  Columns with none and with more than one are counted. The edge's
  coordinate: the columns file's entry_depth (−τ, or the fraction) at the
  edge's offset, linear. Per-column edges: measures/edges/<letter>_<box>.npz.
- Extended range: the column samples from the surface to the edge + 0.5 mm
  of path. EV by depth there: as EV by depth, with the depth limit = the
  coordinate at the edge's offset + 0.5 mm (columns without an edge, or
  whose trace ends before that offset, are left out and counted). The trend
  removed is NaN outside the cortex label dilated 0.48 mm, so the samples
  counted (n) are given beside the raw echoes'.
- Spreads of the coordinate (p5, p25, p50, p75, p95, IQR / median) at the
  label entry (the entry_depth at offset 0), at the contrast edge, and at the
  darkest band's minimum (τ: its fraction × the depth at the WM event; R1,
  R2: its fraction); the slope (least squares) and Spearman ρ of the band's
  coordinate against the edge's, over the columns that have both.
- Angle by distance from the WM-label face (where <box>/orient-wO.npz, the
  data normal on the tissue of Ω, exists): voxels within 1.3 mm of the patch
  with φ > 0 and that normal's c ≥ 0.3, binned by
  patch_tau_lib.wm_face_distance (WM_FACE_BINS; the label only bins). ∇f
  per voxel index: central differences where both neighbours are finite,
  one-sided where one is, divided by the voxel size; the angle
  arccos(|∇f·n̂| / |∇f|) in degrees, its median per bin, with that same
  reference normal for every candidate.
- Guards, over the patch's voxels (item-1/<box>/patch.nii.gz): ∇f by
  patch_lib.gradient (the three-point derivative; surface value 0) with the
  domain = the voxels where the field is finite and φ > 0 (for τ files that
  is Ω), on a crop of the box round the patch with a 3-voxel margin (the
  stencil reads ±1 voxels, so the crop changes nothing). ĝ_D0 from
  D0/g_d0.npz when it is there; otherwise the unit vector from the voxel
  centre to its closest point on SURF_NAME's mesh (patch_tau_lib's Surf.closest,
  the formula of patch_tau_lib.omega). The fold share is the share of the
  patch voxels with a finite gradient and a ĝ_D0 where ∇τ·ĝ_D0 < 0; for R1
  and R2 ∇(−fraction)·ĝ_D0 < 0. The angle: arccos(|∇f·n̂| / |∇f| |n̂|) in
  degrees at patch voxels with c ≥ 0.7 and n̂ ≠ 0 (orient.npz of the box).
- Darkest band, per candidate on the fraction grid: P_c = echo 3, trend
  removed; S_c = the mean of P over the columns whose flat positions are
  within 0.5 mm of column c (c included; NaN ignored). The pooled profile is
  the mean of P over all columns; its interior minimum is its lowest sample
  k* with 1 ≤ k* ≤ n − 2 below both neighbours. Path length at a fraction:
  along the column, the first s where the running maximum of the column's
  depth (τ: −coord, read as a fraction by dividing by depth_wm; R: coord)
  reaches it, linear between samples. A column's minimum: its lowest
  interior local minimum of S_c (below both neighbours, both finite) among
  the samples whose path length is within 0.6 mm of the path length of the
  fraction f_{k*} on that column. Columns with none are counted. Reported:
  IQR of the minimum's fraction (on the 1/60 grid, not refined), and the
  Spearman rank correlation of it with the mean curvature H = (k1 + k2) / 2
  of SURF_NAME's mesh (frame.mesh_curvatures, sigma 1 mm) at the column's
  start vertex. Sign of H: the mesh normals point into the tissue, so the
  outward normals −n are passed; H > 0 = convex (a crown), H < 0 = a fundus.
- Level shifts: |difference of the minimum's path length| over the pairs of
  columns, both with a minimum, < 0.3 mm apart on the flat map (KD-tree
  pairs); the shares > 0.16 and > 0.32 mm.
- Scale (τ candidates): |∇τ| at the patch voxels (median, 5th, 95th
  percentiles); depth / path length at s = 1, 2, 3 mm (samples of s nearest,
  on columns with stop ≥ that sample), median and count; depth at the WM event
  as a map (figure).
- Noise floor: |field difference| at the patch voxels where both are finite
  (percentiles 50, 90, 99, max): D2c vs D2c-fromD1 and D1-r1 vs D0 per box;
  every candidate box vs large, the large box's array read at box index +
  (lo_box − lo_large), lo from patch_lib.load_box. The D2 grid check's
  difference is quoted from the run.json files under D2-grid (and D2c), not
  computed.
- Time and peak memory: Seconds and PeakMemoryGB of the candidate's run.json
  (D2: also BuildSeconds + the Solves' Seconds, and the CG iterations, since
  a stage's Seconds may not hold its solves) and of its columns/columns.json (or run.json) if it exists (there the peak
  is PeakMemoryGB_process_so_far when PeakMemoryGB is absent). Cost at 50 µm: arithmetic only,
  linear in voxels (see measures.md).
- Views: unfolded sections along the flat axes u and v through the centre
  (the disc's centre vertex maps to (0, 0)): at each 0.16 mm of position the
  column nearest the axis line within 0.16 mm, its profile against the own
  coordinate (τ candidates also against the fraction). Maps on grid_u, grid_v,
  grid_col at fractions 0.2, 0.4, 0.6, 0.8 (and, τ candidates, depths 0.5–2.5
  mm), the sample nearest the value. Echoes 2 and 3, trend removed. Colour
  limits per echo are shared by all candidates of a box (the 2nd and 98th
  percentiles of the pooled values) so that the blind views compare.
No ranking and no conclusions are made here.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import scipy.sparse as sp
from scipy import ndimage as ndi
from scipy import stats
from scipy.spatial import cKDTree

import patch_lib as PL
import patch_surface_lib as SL
import patch_tau_lib as TL
from baillarger.frame import mesh_curvatures

CANDS = ["D0", "R1", "R2", "D1-r1", "D1-r3", "D2a", "D2b", "D2c", "D2c-fromD1",
         "D1-r3-w12", "D2a-w12", "D2b-w12", "D2c-w12", "D2a-wO"]
BOXES = ["box", "large"]
SEED = 20261217
FRACTIONS = [0.2, 0.4, 0.6, 0.8]
DEPTHS = [0.5, 1.0, 1.5, 2.0, 2.5]
EV_FRAC_BINS = 40
EV_DEPTH_BIN = 0.08
SMOOTH_MM = 0.5
WINDOW_MM = 0.6
PAIR_MM = 0.3
SHIFTS = [0.16, 0.32]
C_MIN = 0.7
CURV_SIGMA = 1.0
RATIO_S = [1.0, 2.0, 3.0]
SECTION_STEP = 0.16
CROP_MARGIN = 3
#: the contrast edge (see the module docstring), mm of path from the WM event
EDGE_PROFILE_MM = 1.0
EDGE_PLATEAU_MM = 0.6
EDGE_WINDOW_MM = 0.6
EDGE_MARGIN_MM = 0.5
TOL = 1e-6
PCTS = [50, 90, 99, 100]


def letters() -> dict[str, str]:
    abc = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"))
    perm = np.random.default_rng(SEED).permutation(abc)
    return {c: str(perm[i]) for i, c in enumerate(CANDS)}


def r(x: Any, n: int = 4) -> Any:
    if x is None:
        return None
    x = float(x)
    return None if not np.isfinite(x) else round(x, n)


def pct(x: np.ndarray, q: list[float]) -> list[Any]:
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if not len(x):
        return [None] * len(q)
    return [float(f"{v:.4g}") for v in np.percentile(x, q)]


# ------------------------------------------------------------------ inputs

class Cand:
    def __init__(self, d: Path) -> None:
        self.dir = d
        self.field_name = TL.TAU if (d / TL.TAU).exists() else TL.FRACTION
        self.has_field = (d / self.field_name).exists()
        self.has_cols = (d / "columns" / "columns.npz").exists()
        self.run = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else None
        self.cols_run = None
        for nm in ("columns.json", "run.json"):
            cr = d / "columns" / nm
            if cr.exists():
                self.cols_run = json.loads(cr.read_text())
                break
        self._z: dict[str, np.ndarray] | None = None

    @property
    def z(self) -> dict[str, np.ndarray]:
        if self._z is None:
            with np.load(self.dir / "columns" / "columns.npz", allow_pickle=False) as f:
                self._z = {k: f[k] for k in f.files}
        return self._z

    @property
    def kind(self) -> str:
        return str(self.z["kind"])

    def field(self) -> np.ndarray:
        return PL.load_nifti(self.dir / self.field_name)


class BoxCtx:
    """Per box: the crop, the patch, the surface, ĝ_D0 and n̂, c at the patch
    voxels, H at the mesh vertices."""

    def __init__(self, name: str, item1: Path, item2: Path, item3: Path, surf_name: str) -> None:
        self.name = name
        self.box = PL.load_box(item1 / name)
        self.patch = PL.patch_mask(self.box, item1 / name)
        self.pijk = np.argwhere(self.patch)
        self.surf = TL.load_surface(item2 / name / surf_name, self.box)
        s = SL.read_surface(item2 / name / surf_name, self.box)
        nrm = s.normals
        k1, k2 = mesh_curvatures(s.V_mm, s.F, -nrm, CURV_SIGMA)
        self.H = 0.5 * (k1 + k2)
        lo = self.pijk.min(0) - CROP_MARGIN
        hi = self.pijk.max(0) + CROP_MARGIN + 1
        self.lo_c = np.maximum(lo, 0)
        self.hi_c = np.minimum(hi, self.box.shape)
        self.sl = tuple(slice(int(a), int(b)) for a, b in zip(self.lo_c, self.hi_c))
        self.phi_c = self.surf.phi[self.sl]
        self.pc = self.pijk - self.lo_c  # patch voxels in the crop
        self.g_src, self.g = self._g_d0(item3 / surf_name / name / "D0" / "g_d0.npz")
        ref = item3 / surf_name / name / "orient-wO.npz"
        self.ang: dict[str, np.ndarray] | None = None
        if ref.exists():
            with np.load(ref) as zr:
                nr, cr = zr["n"], zr["c"]
            near = ndi.distance_transform_edt(~self.patch, sampling=self.box.vox) <= 1.3 + 1e-6
            sel = near & (self.surf.phi > 0) & (cr >= 0.3)
            ijk = np.argwhere(sel)
            self.ang = {"ijk": ijk, "n": nr[tuple(ijk.T)].astype(np.float64),
                        "bin": np.digitize(TL.wm_face_distance(self.box)[sel], TL.WM_FACE_BINS[1:-1]),
                        "source": np.array(str(ref))}
        on = item3 / name / "orient.npz"
        if on.exists():
            with np.load(on) as zo:
                self.n = zo["n"][tuple(self.pijk.T)].astype(np.float64)
                self.c = zo["c"][tuple(self.pijk.T)].astype(np.float64)
        else:
            self.n = self.c = None

    def _g_d0(self, path: Path) -> tuple[str, np.ndarray]:
        g = np.full((len(self.pijk), 3), np.nan)
        if path.exists():
            with np.load(path) as z:
                ijk, gg = z["ijk"].astype(np.int64), z["g"].astype(np.float64)
            idx = -np.ones(self.box.shape, np.int64)
            idx[tuple(ijk.T)] = np.arange(len(ijk))
            j = idx[tuple(self.pijk.T)]
            g[j >= 0] = gg[j[j >= 0]]
            return str(path), g
        Q, d, _ = self.surf.closest(self.pijk)
        ok = (self.surf.phi[tuple(self.pijk.T)] > 0) & (d <= TL.OMEGA_MM)
        dmm = (self.surf.to_vox(Q) - self.pijk) * self.box.vox
        nn = np.linalg.norm(dmm, axis=1, keepdims=True)
        gg = np.divide(dmm, nn, out=np.full_like(dmm, np.nan), where=nn > 0)
        g[ok] = gg[ok]
        return "closest points on the surface mesh (computed here)", g

    def angle_by_wm_face(self, f: np.ndarray) -> dict[str, Any] | None:
        if self.ang is None:
            return None
        ijk = self.ang["ijk"]
        shp = np.array(self.box.shape)
        g = np.full((len(ijk), 3), np.nan)
        f0 = f[tuple(ijk.T)].astype(np.float64)
        for a in range(3):
            vals = []
            for dlt in (1, -1):
                q = ijk.copy()
                q[:, a] += dlt
                ok = (q[:, a] >= 0) & (q[:, a] < shp[a])
                v = np.full(len(ijk), np.nan)
                v[ok] = f[tuple(q[ok].T)]
                vals.append(v)
            fp, fm = vals
            h = float(self.box.vox[a])
            c = (fp - fm) / (2 * h)
            g[:, a] = np.where(np.isfinite(c), c, np.where(np.isfinite(fp), (fp - f0) / h, (f0 - fm) / h))
        nn = np.linalg.norm(g, axis=1)
        ok = np.isfinite(g).all(1) & (nn > 0)
        cosv = np.abs(np.einsum("ij,ij->i", g[ok], self.ang["n"][ok])) / nn[ok]
        ang = np.degrees(np.arccos(np.clip(cosv, 0, 1)))
        b = self.ang["bin"][ok]
        labels = TL.wm_face_bin_labels()
        return {"Reference": str(self.ang["source"]),
                "Bins": [{"Bin": labels[i], "n": int((b == i).sum()),
                          "Median": r(float(np.median(ang[b == i]))) if (b == i).any() else None}
                         for i in range(len(labels))]}

    def grad(self, f: np.ndarray) -> np.ndarray:
        """∇f (n_patch, 3) at the patch voxels, NaN where an axis has none."""
        fc = f[self.sl].astype(np.float64)
        dom = np.isfinite(fc) & (self.phi_c > 0)
        G = PL.gradient(np.where(dom, fc, np.nan), self.phi_c, dom, self.box.vox)
        return G[tuple(self.pc.T)]


# ------------------------------------------------------------------ column helpers

def frac_profile(z: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(f grid, trend-removed (nc, nf, 3), raw (nc, nf, 3)) on the fraction."""
    if str(z["kind"]) == "tau":
        return z["f_steps"], z["unfold_f_dt"], z["unfold_f"]
    return z["u_coord"], z["unfold_dt"], z["unfold"]


def depth_of_path(z: dict[str, np.ndarray]) -> np.ndarray:
    """(nc, ns) the column's coordinate as a fraction (NaN after stop): τ:
    −coord / depth_wm; R: coord."""
    coord = np.array(z["coord"], np.float64)
    ns = coord.shape[1]
    after = np.arange(ns)[None, :] > z["stop"][:, None]
    coord[after] = np.nan
    if str(z["kind"]) == "tau":
        dw = np.asarray(z["depth_wm"], np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            return -coord / dw[:, None]
    return coord


def s_at(prof: np.ndarray, s: np.ndarray, target: float) -> float:
    """First s where the running maximum of prof reaches target (linear)."""
    ok = np.isfinite(prof)
    if not ok.any():
        return np.nan
    p = np.where(ok, prof, -np.inf)
    m = np.maximum.accumulate(p)
    k = int(np.argmax(m >= target)) if (m >= target).any() else -1
    if k < 0:
        return np.nan
    if k == 0:
        return float(s[0])
    a, b = m[k - 1], m[k]
    if not np.isfinite(a) or b == a:
        return float(s[k])
    return float(s[k - 1] + (target - a) / (b - a) * (s[k] - s[k - 1]))


def interior_minima(p: np.ndarray) -> np.ndarray:
    """Indices 1..n-2 below both (finite) neighbours."""
    a, b, c = p[:-2], p[1:-1], p[2:]
    with np.errstate(invalid="ignore"):
        m = np.isfinite(a) & np.isfinite(b) & np.isfinite(c) & (b < a) & (b < c)
    return np.nonzero(m)[0] + 1


def explained(x: np.ndarray, b: np.ndarray, nb: int) -> tuple[Any, Any, int]:
    """EV (plain mean over bins of the within-bin variance), EVp (pooled), n."""
    ok = np.isfinite(x) & (b >= 0) & (b < nb)
    x, b = x[ok], b[ok]
    if len(x) < 3:
        return None, None, int(len(x))
    V = x.var()
    cnt = np.bincount(b, minlength=nb).astype(float)
    s1 = np.bincount(b, x, minlength=nb)
    s2 = np.bincount(b, x * x, minlength=nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = s2 / cnt - (s1 / cnt) ** 2
    use = cnt >= 2
    W = float(np.mean(var[use]))
    Wp = float(np.sum(var[use] * cnt[use]) / cnt[use].sum())
    return r(1 - W / V), r(1 - Wp / V), int(len(x))


def ev_fraction(z: dict[str, np.ndarray]) -> dict[str, Any]:
    f, dt, raw = frac_profile(z)
    bins = np.minimum(np.floor(np.asarray(f) * EV_FRAC_BINS).astype(int), EV_FRAC_BINS - 1)
    B = np.broadcast_to(bins[None, :], dt.shape[:2])
    out: dict[str, Any] = {}
    for name, arr in (("dt", dt), ("raw", raw)):
        for e in range(3):
            ev, evp, n = explained(arr[..., e].ravel(), B.ravel(), EV_FRAC_BINS)
            out[f"{name}_echo{e + 1}"] = {"EV": ev, "EVp": evp, "n": n}
    out["ColumnsWithProfile"] = int(np.isfinite(dt[..., 2]).any(1).sum())
    return out


def ev_depth(z: dict[str, np.ndarray]) -> dict[str, Any]:
    d = np.asarray(z["u_coord"], np.float64)
    dw = np.asarray(z["depth_wm"], np.float64)
    nb = int(np.ceil(d.max() / EV_DEPTH_BIN + 1e-9)) + 1
    bins = np.floor(d / EV_DEPTH_BIN + 1e-9).astype(int)
    B = np.broadcast_to(bins[None, :], z["unfold_dt"].shape[:2])
    keep = d[None, :] <= dw[:, None]  # NaN depth_wm: all False
    out: dict[str, Any] = {}
    for name, arr in (("dt", z["unfold_dt"]), ("raw", z["unfold"])):
        for e in range(3):
            x = np.where(keep, arr[..., e], np.nan)
            ev, evp, n = explained(x.ravel(), B.ravel(), nb)
            out[f"{name}_echo{e + 1}"] = {"EV": ev, "EVp": evp, "n": n}
    out["ColumnsWithEvent"] = int(np.isfinite(dw).sum())
    return out


def first_up(off: np.ndarray, sc: np.ndarray, level: float) -> float:
    """The first offset (scanning upward) where sc reaches level from below,
    linear; NaN if none."""
    a, b = sc[:-1], sc[1:]
    with np.errstate(invalid="ignore"):
        hit = (a < level) & (b >= level)
    if not hit.any():
        return float("nan")
    j = int(np.argmax(hit))
    return float(off[j] + (level - a[j]) / (b[j] - a[j]) * (off[j + 1] - off[j]))


def spread(x: np.ndarray) -> dict[str, Any] | None:
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if x.size < 3:
        return None
    q = np.percentile(x, [5, 25, 50, 75, 95])
    return {"n": int(x.size), **{f"p{k}": r(v) for k, v in zip((5, 25, 50, 75, 95), q, strict=True)},
            "IQROverMedian": r((q[3] - q[1]) / q[2]) if q[2] != 0 else None}


def interp_rows(off: np.ndarray, vals: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Per row, vals (n, K) on the offsets off (K,) at the offset at (n,),
    linear between the two samples that bracket it; NaN if either is NaN or
    at is outside."""
    step = off[1] - off[0]
    out = np.full(len(at), np.nan)
    ok = np.isfinite(at) & (at >= off[0] - TOL) & (at <= off[-1] + TOL)
    i = np.flatnonzero(ok)
    t = (at[i] - off[0]) / step
    j = np.clip(np.floor(t + TOL).astype(int), 0, len(off) - 2)
    w = np.clip(t - j, 0.0, 1.0)
    out[i] = (1 - w) * vals[i, j] + w * vals[i, j + 1]
    return out


def contrast_edge(z: dict[str, np.ndarray], sigma: np.ndarray) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    off = np.asarray(z["entry_offsets"], np.float64)
    E = np.asarray(z["entry_echoes"], np.float64)
    D = np.asarray(z["entry_depth"], np.float64)
    has = np.asarray(z["wm_step"]) >= 0
    nc = len(has)
    sel = np.abs(off) <= EDGE_PROFILE_MM + TOL
    o = off[sel]
    rec: dict[str, Any] = {"ColumnsWithWMEvent": int(has.sum()), "Echoes": {}}
    cnr = np.full(3, np.nan)
    plateaus = {}
    for e in range(3):
        P = E[has][:, sel, e]
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            pooled = np.nanmedian(P, 0)
        gm = float(np.nanmedian(pooled[o <= -EDGE_PLATEAU_MM + TOL]))
        wm = float(np.nanmedian(pooled[o >= EDGE_PLATEAU_MM - TOL]))
        sc = (pooled - gm) / (wm - gm) if wm != gm else np.full_like(pooled, np.nan)
        h, w10, w90 = first_up(o, sc, 0.5), first_up(o, sc, 0.1), first_up(o, sc, 0.9)
        cnr[e] = abs(wm - gm) / sigma[e]
        plateaus[e] = (gm, wm)
        rec["Echoes"][f"echo{e + 1}"] = {
            "GM": r(gm, 2), "WM": r(wm, 2), "Contrast": r(wm - gm, 2), "ContrastToNoise": r(cnr[e], 3),
            "HalfOffsetMM": r(h), "Offset10MM": r(w10), "Offset90MM": r(w90), "Width10to90MM": r(w90 - w10),
            "ColumnsFiniteAtEveryOffset": int(np.isfinite(P).all(1).sum()),
            "ColumnsFiniteAtPlus1mm": int(np.isfinite(P[:, -1]).sum()),
            "ColumnsInWMPlateau": int(np.isfinite(P[:, o >= EDGE_PLATEAU_MM - TOL]).any(1).sum())}
    if not np.isfinite(cnr).any():
        rec["Note"] = "no finite mean profile"
        return rec, {}
    e = int(np.nanargmax(cnr))
    gm, wm = plateaus[e]
    half = 0.5 * (gm + wm)
    rec["EchoUsed"] = e + 1
    rec["HalfLevel"] = r(half, 2)
    win = np.abs(off) <= EDGE_WINDOW_MM + TOL
    ow = off[win]
    d = E[:, win, e] - half
    a, b = d[:, :-1], d[:, 1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        cross = np.isfinite(a) & np.isfinite(b) & (((a < 0) & (b >= 0)) | ((a > 0) & (b <= 0)))
        x = ow[:-1][None, :] + a / (a - b) * (ow[1] - ow[0])
    x = np.where(cross, x, np.nan)
    ncross = cross.sum(1)
    with np.errstate(invalid="ignore"):
        best = np.nanargmin(np.where(np.isfinite(x), np.abs(x), np.inf), axis=1)
    edge = np.where(ncross > 0, x[np.arange(nc), best], np.nan)
    edge[~has] = np.nan
    edge_depth = interp_rows(off, D, edge)
    entry_depth = interp_rows(off, D, np.where(has, 0.0, np.nan))
    lim_depth = interp_rows(off, D, edge + EDGE_MARGIN_MM)
    rec["Crossings"] = {"None": int((has & (ncross == 0)).sum()), "One": int((has & (ncross == 1)).sum()),
                        "MoreThanOne": int((has & (ncross > 1)).sum())}
    rec["EdgeMinusEntryMM"] = {"n": int(np.isfinite(edge).sum()),
                               **{f"p{k}": v for k, v in zip((1, 5, 25, 50, 75, 95, 99),
                                                             pct(edge, [1, 5, 25, 50, 75, 95, 99]), strict=True)}}
    arrays = {"edge_offset_mm": edge, "edge_depth": edge_depth, "entry_depth": entry_depth,
              "limit_depth": lim_depth, "n_crossings": ncross, "echo": np.array(e + 1),
              "half_level": np.array(half)}
    return rec, arrays


def ev_depth_to(z: dict[str, np.ndarray], lim: np.ndarray) -> dict[str, Any]:
    """ev_depth with the depth limit lim (per column) for the WM event's depth."""
    d = np.asarray(z["u_coord"], np.float64)
    nb = int(np.ceil(d.max() / EV_DEPTH_BIN + 1e-9)) + 1
    bins = np.floor(d / EV_DEPTH_BIN + 1e-9).astype(int)
    B = np.broadcast_to(bins[None, :], z["unfold_dt"].shape[:2])
    keep = d[None, :] <= lim[:, None]  # NaN: all False
    out: dict[str, Any] = {}
    for name, arr in (("dt", z["unfold_dt"]), ("raw", z["unfold"])):
        for e in range(3):
            x = np.where(keep, arr[..., e], np.nan)
            ev, evp, n = explained(x.ravel(), B.ravel(), nb)
            out[f"{name}_echo{e + 1}"] = {"EV": ev, "EVp": evp, "n": n}
    has = np.asarray(z["wm_step"]) >= 0
    out["ColumnsUsed"] = int(np.isfinite(lim).sum())
    out["ColumnsLeftOut"] = int((has & ~np.isfinite(lim)).sum())
    return out


def edge_map_figure(letter: str, z: dict[str, np.ndarray], edge: np.ndarray, rec: dict[str, Any], fig_dir: Path,
                    boxname: str) -> str:
    plt = _plt()
    col = z["grid_col"]
    m = np.full(col.shape, np.nan)
    m[col >= 0] = edge[col[col >= 0]]
    fig, p = plt.subplots(figsize=(6.5, 5.5))
    im = p.pcolormesh(*mesh_args(z, m), cmap="RdBu_r", vmin=-EDGE_WINDOW_MM, vmax=EDGE_WINDOW_MM, shading="nearest")
    p.set_aspect("equal")
    p.set_xlabel("flat u")
    p.set_ylabel("flat v")
    plt.colorbar(im, ax=p, label="contrast edge − label entry (mm of path; + = deeper)")
    cr = rec.get("Crossings", {})
    p.set_title(f"{letter} ({boxname}): contrast edge − WM-label entry, echo {rec.get('EchoUsed')}\n"
                f"white: no crossing within ± {EDGE_WINDOW_MM} mm ({cr.get('None')} columns)", fontsize=9)
    plt.tight_layout()
    fp = fig_dir / f"{letter}_{boxname}_edge-minus-entry.png"
    plt.savefig(fp, dpi=80)
    plt.close()
    return fp.name


def neighbours(uv: np.ndarray, rad: float) -> sp.csr_matrix:
    t = cKDTree(uv)
    pairs = t.query_pairs(rad, output_type="ndarray")
    n = len(uv)
    i = np.concatenate([pairs[:, 0], pairs[:, 1], np.arange(n)])
    j = np.concatenate([pairs[:, 1], pairs[:, 0], np.arange(n)])
    return sp.csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))


def darkest_band(z: dict[str, np.ndarray], H: np.ndarray) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    f, dt, _ = frac_profile(z)
    f = np.asarray(f, np.float64)
    P = dt[..., 2].astype(np.float64)
    nc = len(P)
    W = neighbours(z["uv"], SMOOTH_MM)
    fin = np.isfinite(P)
    with np.errstate(invalid="ignore", divide="ignore"):
        S = (W @ np.where(fin, P, 0.0)) / (W @ fin.astype(float))
    pooled = np.nanmean(P, axis=0) if fin.any() else np.full(len(f), np.nan)
    mins = interior_minima(pooled)
    fmin = np.full(nc, np.nan)
    smin = np.full(nc, np.nan)
    rec: dict[str, Any] = {"Columns": nc, "ColumnsWithProfile": int(fin.any(1).sum())}
    if not len(mins):
        rec["PooledInteriorMinimum"] = None
        rec["Note"] = "the pooled profile has no interior minimum"
        return rec, fmin, smin
    ks = int(mins[np.argmin(pooled[mins])])
    rec["PooledInteriorMinimum"] = {"Fraction": r(f[ks]), "Value": r(pooled[ks]),
                                    "AllInteriorMinima": [r(f[k]) for k in mins]}
    prof = depth_of_path(z)
    s = np.asarray(z["s"], np.float64)
    none = 0
    for c in range(nc):
        if not fin[c].any():
            continue
        sc = np.array([s_at(prof[c], s, t) for t in f])
        s0 = sc[ks]
        if not np.isfinite(s0):
            none += 1
            continue
        cand = interior_minima(S[c])
        with np.errstate(invalid="ignore"):
            cand = cand[np.abs(sc[cand] - s0) <= WINDOW_MM]
        if not len(cand):
            none += 1
            continue
        k = int(cand[np.argmin(S[c][cand])])
        fmin[c], smin[c] = f[k], sc[k]
    ok = np.isfinite(fmin)
    rec["ColumnsWithMinimum"] = int(ok.sum())
    rec["ColumnsWithProfileButNoMinimum"] = int(none)
    if ok.sum() >= 3:
        q1, q2, q3 = np.percentile(fmin[ok], [25, 50, 75])
        rec["MinimumFraction_Q1_Median_Q3"] = [r(q1), r(q2), r(q3)]
        rec["IQR"] = r(q3 - q1)
        h = H[np.asarray(z["vertex"], np.int64)][ok]
        rho, p = stats.spearmanr(fmin[ok], h)
        rec["SpearmanWithH"] = {"rho": r(rho), "p": r(p, 6), "n": int(ok.sum())}
        rec["MinimumPathLength_Q1_Median_Q3"] = pct(smin[ok], [25, 50, 75])
    # level shifts
    t = cKDTree(z["uv"])
    pairs = t.query_pairs(PAIR_MM, output_type="ndarray")
    if len(pairs):
        both = ok[pairs[:, 0]] & ok[pairs[:, 1]]
        d = np.abs(smin[pairs[both, 0]] - smin[pairs[both, 1]])
        rec["LevelShifts"] = {"Pairs": int(both.sum()), "PairsAll": int(len(pairs)),
                              **{f"ShareAbove{x}": r((d > x).mean()) if len(d) else None for x in SHIFTS},
                              "AbsDiff_p50_p90_p99": pct(d, [50, 90, 99])}
    return rec, fmin, smin


def depth_ratio(z: dict[str, np.ndarray]) -> dict[str, Any]:
    s = np.asarray(z["s"], np.float64)
    out = {}
    for sv in RATIO_S:
        k = int(np.argmin(np.abs(s - sv)))
        ok = z["stop"] >= k
        dep = -np.asarray(z["coord"], np.float64)[ok, k]
        ratio = dep / s[k]
        out[f"s{sv:g}"] = {"MedianRatio": r(np.nanmedian(ratio)) if np.isfinite(ratio).any() else None,
                           "n": int(np.isfinite(ratio).sum())}
    return out


# ------------------------------------------------------------------ figures

def _plt() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def mesh_args(z: dict[str, np.ndarray], m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """pcolormesh arguments for a map on grid_col: grid_u, grid_v are the axes
    (nu,), (nv,) with grid_col (nu, nv), or (nu, nv) arrays."""
    gu, gv = np.asarray(z["grid_u"]), np.asarray(z["grid_v"])
    if gu.ndim == 1:
        return gu, gv, m.T
    return gu, gv, m


def map_values(z: dict[str, np.ndarray], prof: np.ndarray, grid: np.ndarray, value: float, echo: int) -> np.ndarray:
    k = int(np.argmin(np.abs(np.asarray(grid) - value)))
    col = z["grid_col"]
    v = prof[:, k, echo]
    out = np.full(col.shape, np.nan)
    m = col >= 0
    out[m] = v[col[m]]
    return out


def section(z: dict[str, np.ndarray], prof: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Columns nearest the line through (0, 0) along flat axis `axis`, every
    SECTION_STEP; (positions, (npos, nk, 3))."""
    uv = np.asarray(z["uv"], np.float64)
    t = cKDTree(uv)
    lo, hi = uv[:, axis].min(), uv[:, axis].max()
    pos = np.arange(np.ceil(lo / SECTION_STEP), np.floor(hi / SECTION_STEP) + 1) * SECTION_STEP
    pts = np.zeros((len(pos), 2))
    pts[:, axis] = pos
    d, j = t.query(pts)
    out = np.full((len(pos),) + prof.shape[1:], np.nan)
    ok = d <= SECTION_STEP
    out[ok] = prof[j[ok]]
    return pos, out


def figures(letter: str, z: dict[str, np.ndarray], fig_dir: Path, lim: dict[int, tuple[float, float]],
            boxname: str) -> list[str]:
    plt = _plt()
    files = []
    tau = str(z["kind"]) == "tau"
    f, fdt, _ = frac_profile(z)
    cmap = "RdBu_r"
    # sections
    # τ axes in a.u. for every letter: a unit per candidate would undo the blind letters
    sets = [("own", np.asarray(z["u_coord"]), z["unfold_dt"], "−τ (a.u.)" if tau else "fraction")]
    if tau:
        sets.append(("fraction", np.asarray(f), fdt, "fraction"))
    fig, axs = plt.subplots(2, 2 * len(sets), figsize=(5 * 2 * len(sets), 8), squeeze=False)
    for si, (nm, grid, prof, ylab) in enumerate(sets):
        for ai, an in enumerate("uv"):
            pos, sec = section(z, prof, ai)
            for ei, e in enumerate((1, 2)):
                p = axs[ei, 2 * si + ai]
                if len(pos):
                    im = p.pcolormesh(pos, grid, sec[..., e].T, cmap=cmap, vmin=lim[e][0], vmax=lim[e][1],
                                      shading="nearest")
                    plt.colorbar(im, ax=p, fraction=0.04)
                p.invert_yaxis()
                p.set_xlabel(f"flat {an} (mm), other axis 0")
                p.set_ylabel(ylab)
                p.set_title(f"{letter}: echo {e + 1} trend removed, along {an}, {nm}", fontsize=9)
    fig.suptitle(f"{letter} ({boxname}): unfolded sections through the centre", fontsize=11)
    plt.tight_layout()
    fp = fig_dir / f"{letter}_{boxname}_sections.png"
    plt.savefig(fp, dpi=70)
    plt.close()
    files.append(fp.name)
    # maps
    maps = [("fraction", FRACTIONS, np.asarray(f), fdt, "f")]
    if tau:
        maps.append(("depth", DEPTHS, np.asarray(z["u_coord"]), z["unfold_dt"], "−τ (a.u.)"))
    for nm, vals, grid, prof, unit in maps:
        fig, axs = plt.subplots(2, len(vals), figsize=(3.6 * len(vals), 7), squeeze=False)
        for vi, v in enumerate(vals):
            for ei, e in enumerate((1, 2)):
                p = axs[ei, vi]
                m = map_values(z, prof, grid, v, e)
                im = p.pcolormesh(*mesh_args(z, m), cmap=cmap, vmin=lim[e][0], vmax=lim[e][1], shading="nearest")
                p.set_aspect("equal")
                p.set_title(f"echo {e + 1}, {unit} {v:g}", fontsize=9)
                plt.colorbar(im, ax=p, fraction=0.04)
        fig.suptitle(f"{letter} ({boxname}): maps at {nm}s, trend removed (flat mm)", fontsize=11)
        plt.tight_layout()
        fp = fig_dir / f"{letter}_{boxname}_maps-{nm}.png"
        plt.savefig(fp, dpi=70)
        plt.close()
        files.append(fp.name)
    if tau:
        col = z["grid_col"]
        m = np.full(col.shape, np.nan)
        m[col >= 0] = np.asarray(z["depth_wm"], np.float64)[col[col >= 0]]
        fig, p = plt.subplots(figsize=(6, 5))
        im = p.pcolormesh(*mesh_args(z, m), cmap="viridis", vmin=0, vmax=4.5, shading="nearest")
        p.set_aspect("equal")
        plt.colorbar(im, ax=p, label="−τ at the WM event (a.u.)")
        p.set_title(f"{letter} ({boxname}): −τ at the WM event (white: none)", fontsize=10)
        plt.tight_layout()
        fp = fig_dir / f"{letter}_{boxname}_depth-wm.png"
        plt.savefig(fp, dpi=70)
        plt.close()
        files.append(fp.name)
    return files


# ------------------------------------------------------------------ main

def noise(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    d = np.abs(a - b)
    ok = np.isfinite(d)
    return {"n": int(ok.sum()), "p50_p90_p99_max": pct(d[ok], PCTS)}


def find_grid_check(root: Path) -> dict[str, Any]:
    """Keys mentioning a grid / difference in the run.json files of D2-grid and D2c."""
    out: dict[str, Any] = {}

    def walk(o: Any, path: str) -> None:
        if isinstance(o, dict):
            for k, v in o.items():
                p = f"{path}.{k}" if path else k
                if any(w in k.lower() for w in ("grid", "fine", "differ")):
                    out[p] = v
                else:
                    walk(v, p)

    for rj in sorted(list(root.glob("*/D2-grid/**/run.json")) + list(root.glob("*/D2c/run.json"))):
        walk(json.loads(rj.read_text()), str(rj.relative_to(root)))
    return out


def main(item1: Path, item2: Path, item3s: Path, surf_name: str, noise_path: Path) -> None:
    from baillarger.orient_noise import read_noise

    sigma = np.asarray(read_noise(noise_path).sigma, np.float64)
    out = item3s / "measures"
    figd = out / "figures"
    figd.mkdir(parents=True, exist_ok=True)
    run = PL.Run(out, {"Seed": SEED, "Fractions": FRACTIONS, "Depths": DEPTHS, "EVFractionBins": EV_FRAC_BINS,
                       "EVDepthBinMM": EV_DEPTH_BIN, "SmoothMM": SMOOTH_MM, "WindowMM": WINDOW_MM,
                       "PairMM": PAIR_MM, "Shifts": SHIFTS, "CMin": C_MIN, "CurvatureSigmaMM": CURV_SIGMA,
                       "RatioS": RATIO_S, "SectionStepMM": SECTION_STEP,
                       "EdgeProfileMM": EDGE_PROFILE_MM, "EdgePlateauMM": EDGE_PLATEAU_MM,
                       "EdgeWindowMM": EDGE_WINDOW_MM, "EdgeMarginMM": EDGE_MARGIN_MM,
                       "Noise": str(noise_path), "ThermalSigma": sigma.tolist()})
    key = letters()
    (out / "key.json").write_text(json.dumps({v: k for k, v in sorted(key.items(), key=lambda kv: kv[1])}, indent=1))
    item3 = item3s.parent
    M: dict[str, Any] = {"Surface": surf_name, "Boxes": {}, "Missing": []}
    fields: dict[str, dict[str, np.ndarray]] = {}
    ctxs: dict[str, BoxCtx] = {}
    for bn in BOXES:
        if not (item3s / bn).exists():
            M["Missing"].append(f"{bn}: no directory")
            continue
        ctx = BoxCtx(bn, item1, item2, item3, surf_name)
        ctxs[bn] = ctx
        run.note(f"{bn}: patch voxels {len(ctx.pijk)}, ĝ_D0 from {ctx.g_src}")
        B: dict[str, Any] = {"PatchVoxels": int(len(ctx.pijk)), "GD0Source": ctx.g_src,
                             "OrientPresent": ctx.n is not None, "Candidates": {}}
        if ctx.n is None:
            M["Missing"].append(f"{bn}: orient.npz (no angle to n̂)")
        cands = {c: Cand(item3s / bn / c) for c in CANDS}
        fields[bn] = {}
        # shared colour limits per echo over the box's candidates
        pool: dict[int, list[np.ndarray]] = {1: [], 2: []}
        for c, cd in cands.items():
            if cd.has_cols:
                _, fdt, _ = frac_profile(cd.z)
                for e in (1, 2):
                    v = fdt[..., e]
                    pool[e].append(v[np.isfinite(v)])
        lim = {e: tuple(np.percentile(np.concatenate(pool[e]), [2, 98])) if pool[e] and sum(map(len, pool[e]))
               else (-0.2, 0.2) for e in (1, 2)}
        B["ColourLimits"] = {f"echo{e + 1}": [r(x) for x in lim[e]] for e in (1, 2)}
        for c, cd in cands.items():
            rec: dict[str, Any] = {"Letter": key[c]}
            if not cd.has_field:
                M["Missing"].append(f"{bn}/{c}: field")
            if not cd.has_cols:
                M["Missing"].append(f"{bn}/{c}: columns.npz")
            if cd.run is None:
                M["Missing"].append(f"{bn}/{c}: run.json")
            else:
                rec["Run"] = {"Seconds": cd.run.get("Seconds"), "PeakMemoryGB": cd.run.get("PeakMemoryGB"),
                              "SecondsParts": {k: v for k, v in (cd.run.get("Counts") or {}).items()
                                               if "second" in k.lower() and not isinstance(v, (dict, list))}}
                sol = cd.run.get("Solves")
                if isinstance(sol, list) and sol:
                    ss = [x.get("Seconds") or 0 for x in sol]
                    rec["Run"]["SolveSeconds"] = round(float(sum(ss)), 2)
                    rec["Run"]["CGIterations"] = [x.get("CGIterations") for x in sol]
                    bs = (cd.run.get("Counts") or {}).get("BuildSeconds") or 0
                    rec["Run"]["BuildPlusSolveSeconds"] = round(float(sum(ss) + bs), 2)
            if cd.cols_run is not None:
                rec["ColumnsRun"] = {"Seconds": cd.cols_run.get("Seconds"),
                                     "PeakMemoryGB": cd.cols_run.get("PeakMemoryGB",
                                                                     cd.cols_run.get("PeakMemoryGB_process_so_far"))}
                rec["FlatMapDistortion"] = cd.cols_run.get("Distortion")
                bk = {k: v for k, v in (cd.cols_run.get("Counts") or {}).items() if "backstep" in k}
                if bk:
                    rec["NonMonotoneBackstepQuoted"] = bk
            is_tau = cd.field_name == TL.TAU
            if cd.has_field:
                f = cd.field()
                fields[bn][c] = f
                rec["FieldVoxels"] = int(np.isfinite(f).sum())
                g = ctx.grad(f)
                gs = g if is_tau else -g
                gok = np.all(np.isfinite(gs), 1)
                both = gok & np.all(np.isfinite(ctx.g), 1)
                dot = np.einsum("ij,ij->i", gs[both], ctx.g[both])
                gr: dict[str, Any] = {"PatchVoxelsWithGradient": int(gok.sum()),
                                      "PatchVoxelsWithGradientAndG": int(both.sum()),
                                      "FoldShare": r((dot < 0).mean(), 6) if both.any() else None,
                                      "FoldVoxels": int((dot < 0).sum())}
                if ctx.n is not None:
                    nn = np.linalg.norm(ctx.n, axis=1)
                    use = gok & (ctx.c >= C_MIN) & (nn > 0)
                    gn = np.linalg.norm(g[use], axis=1)
                    cosv = np.abs(np.einsum("ij,ij->i", g[use], ctx.n[use])) / np.maximum(gn * nn[use], 1e-30)
                    ang = np.degrees(np.arccos(np.clip(cosv, 0, 1)))
                    gr["AngleToN"] = {"n": int(use.sum()), "Median": r(np.median(ang)) if use.any() else None,
                                      "P90": r(np.percentile(ang, 90)) if use.any() else None}
                rec["Guards"] = gr
                if is_tau:
                    rec["AngleByWMFace"] = ctx.angle_by_wm_face(f)
                if is_tau:
                    mag = np.linalg.norm(g[gok], axis=1)
                    rec["GradNorm_p5_p50_p95"] = pct(mag, [5, 50, 95])
            if cd.has_cols:
                z = cd.z
                nc = len(z["vertex"])
                rec["Columns"] = nc
                rec["NonMonotoneToWM"] = {"n": int((~z["monotone"].astype(bool)).sum()),
                                          "Share": r((~z["monotone"].astype(bool)).mean())}
                if "monotone_full_path" in z:
                    mf = ~z["monotone_full_path"].astype(bool)
                    rec["NonMonotoneFullPath"] = {"n": int(mf.sum()), "Share": r(mf.mean())}
                if "start_moved" in z:
                    sh = np.asarray(z["start_shift_mm"], np.float64)
                    mv = z["start_moved"].astype(bool)
                    rec["Starts"] = {"Moved": int(mv.sum()), "Failed": int((~np.isfinite(sh)).sum()),
                                     "ShiftMM_p50_p90_max": pct(sh[mv], [50, 90, 100]) if mv.any() else None}
                rec["ColumnsWithWMEvent"] = int((np.asarray(z["wm_step"]) >= 0).sum())
                if "stop_reason" in z:
                    names = [str(x) for x in z["stop_reasons"]]
                    sr = np.asarray(z["stop_reason"])
                    rm = np.asarray(z["reach_mm"], np.float64)
                    rm = rm[np.isfinite(rm)]
                    rec["Reach"] = {"StopReasons": {k: int((sr == i).sum()) for i, k in enumerate(names)},
                                    "P1_P5_P50": pct(rm, [1, 5, 50]), "Below1mm": int((rm < 1.0 - 1e-6).sum())}
                rec["EVFraction"] = ev_fraction(z)
                band, fmin, _ = darkest_band(z, ctx.H)
                rec["DarkestBand"] = band
                if str(z["kind"]) == "tau":
                    rec["EVDepth"] = ev_depth(z)
                    rec["DepthOverPathLength"] = depth_ratio(z)
                    dw = np.asarray(z["depth_wm"], np.float64)
                    rec["DepthAtWM_p5_p50_p95"] = pct(dw, [5, 50, 95])
                    rec["ColumnsWithDepthWM"] = int(np.isfinite(dw).sum())
                if "entry_echoes" in z:
                    er, ea = contrast_edge(z, sigma)
                    rec["ContrastEdge"] = er
                    if ea:
                        edir = out / "edges"
                        edir.mkdir(exist_ok=True)
                        np.savez_compressed(edir / f"{key[c]}_{bn}.npz", **ea)
                        rec["ContrastEdge"]["Map"] = edge_map_figure(key[c], z, ea["edge_offset_mm"], er, figd, bn)
                        if str(z["kind"]) == "tau":
                            rec["EVDepthToEdge"] = ev_depth_to(z, ea["limit_depth"])
                            band_depth = fmin * np.asarray(z["depth_wm"], np.float64)
                        else:
                            band_depth = fmin
                        both = np.isfinite(band_depth) & np.isfinite(ea["edge_depth"])
                        sp_: dict[str, Any] = {"AtEntry": spread(ea["entry_depth"]),
                                               "AtEdge": spread(ea["edge_depth"]), "AtBand": spread(band_depth),
                                               "BandVsEdge": {"n": int(both.sum())}}
                        if both.sum() >= 3:
                            rho, pv = stats.spearmanr(band_depth[both], ea["edge_depth"][both])
                            sp_["BandVsEdge"].update(
                                Slope=r(float(np.polyfit(ea["edge_depth"][both], band_depth[both], 1)[0])),
                                SpearmanRho=r(rho), SpearmanP=r(pv, 6))
                        rec["CoordinateSpreads"] = sp_
                rec["Figures"] = figures(key[c], z, figd, lim, bn)
                cd._z = None
            B["Candidates"][c] = rec
            run.note(f"{bn}/{c}: done")
        # noise floor within the box
        nf: dict[str, Any] = {}
        pt = tuple(ctx.pijk.T)
        for a, b in (("D2c", "D2c-fromD1"), ("D1-r1", "D0")):
            if a in fields[bn] and b in fields[bn]:
                nf[f"{a} vs {b}"] = noise(fields[bn][a][pt], fields[bn][b][pt])
        B["NoiseFloor"] = nf
        M["Boxes"][bn] = B
    # box vs large
    if "box" in ctxs and "large" in ctxs:
        off = ctxs["box"].box.lo - ctxs["large"].box.lo
        pijk = ctxs["box"].pijk
        lj = pijk + off
        shp = np.array(ctxs["large"].box.shape)
        inside = np.all((lj >= 0) & (lj < shp), 1)
        bl: dict[str, Any] = {"Offset": off.tolist(), "PatchVoxelsInLarge": int(inside.sum())}
        for c in CANDS:
            if c in fields["box"] and c in fields["large"]:
                a = fields["box"][c][tuple(pijk[inside].T)]
                b = fields["large"][c][tuple(lj[inside].T)]
                bl[c] = noise(a, b)
        M["BoxVsLarge"] = bl
    M["GridCheckQuoted"] = find_grid_check(item3s)
    (out / "measures.json").write_text(json.dumps(M, indent=1, default=PL._json))
    (out / "measures.md").write_text(markdown(M, key))
    run.count(Missing=M["Missing"])
    run.done()
    print(out / "measures.md")


# ------------------------------------------------------------------ markdown

def _g(d: Any, *ks: Any) -> Any:
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _f(x: Any) -> str:
    if x is None:
        return "–"
    if isinstance(x, list):
        return ", ".join(_f(v) for v in x)
    if isinstance(x, float):
        return f"{x:.4g}"
    return str(x)


def table(head: list[str], rows: list[list[Any]]) -> str:
    s = "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
    for row in rows:
        s += "| " + " | ".join(_f(v) for v in row) + " |\n"
    return s + "\n"


def markdown(M: dict[str, Any], key: dict[str, str]) -> str:
    L = [f"# τ measures on {M['Surface']}\n",
         "Tables only; no ranking. The readings of each measure are in the docstring of "
         "`prototypes/scripts/patch_tau_measures.py` and summarised here. Figures are named by "
         "code letter only (key.json holds the key); this file names both.\n",
         "Key: " + ", ".join(f"{v} = {k}" for k, v in sorted(key.items(), key=lambda kv: kv[1])) + "\n"]
    if M["Missing"]:
        L.append("Missing: " + "; ".join(M["Missing"]) + "\n")
    for bn, B in M["Boxes"].items():
        C = B["Candidates"]
        nm = [(c, C[c]) for c in CANDS if c in C]
        L.append(f"## Box: {bn}\n")
        L.append(f"Patch voxels {B['PatchVoxels']}; ĝ_D0 from {B['GD0Source']}; colour limits "
                 f"(echo 2, echo 3, trend removed, shared by all candidates): {B['ColourLimits']}.\n")
        L.append("### Guards\n\nFold share: ∇τ·ĝ_D0 < 0 (R1, R2: −∇fraction) at patch voxels with a gradient "
                 "and ĝ_D0. Angle: acute angle ∇τ to n̂ where c ≥ 0.7 (degrees).\n")
        L.append("Non-monotone columns: \"to WM\" counts depth decreases between the start and the WM event "
                 "(the whole column without one); \"full path\" counts every step, also past the WM event "
                 "(the count of the first runs).\n")
        L.append(table(["cand", "letter", "fold share", "fold vox", "n", "non-monotone to WM", "share to WM",
                        "non-monotone full path", "share full path", "starts moved", "starts failed",
                        "angle median", "angle p90", "angle n"],
                       [[c, d["Letter"], _g(d, "Guards", "FoldShare"), _g(d, "Guards", "FoldVoxels"),
                         _g(d, "Guards", "PatchVoxelsWithGradientAndG"), _g(d, "NonMonotoneToWM", "n"),
                         _g(d, "NonMonotoneToWM", "Share"), _g(d, "NonMonotoneFullPath", "n"),
                         _g(d, "NonMonotoneFullPath", "Share"), _g(d, "Starts", "Moved"),
                         _g(d, "Starts", "Failed"), _g(d, "Guards", "AngleToN", "Median"),
                         _g(d, "Guards", "AngleToN", "P90"), _g(d, "Guards", "AngleToN", "n")] for c, d in nm]))
        for ev, title in (("EVFraction", "fraction, 40 bins"), ("EVDepth", "depth, 0.08 mm bins (τ candidates)")):
            L.append(f"### Explained variance, {title}\n\nEV = 1 − (plain mean of within-bin variances)/variance; "
                     "EVp = pooled (count-weighted). Columns from the surface to the WM event.\n")
            rows = []
            for c, d in nm:
                if ev not in d:
                    continue
                e = d[ev]
                rows.append([c, d["Letter"]] + [f"{_f(_g(e, f'{t}_echo{k}', 'EV'))} / {_f(_g(e, f'{t}_echo{k}', 'EVp'))}"
                                                for t in ("dt", "raw") for k in (1, 2, 3)]
                            + [e.get("ColumnsWithProfile", e.get("ColumnsWithEvent"))])
            L.append(table(["cand", "letter"] + [f"{t} e{k} EV / EVp" for t in ("dt", "raw") for k in (1, 2, 3)]
                           + ["columns"], rows))
        L.append("### Darkest band (echo 3, trend removed, fraction) and level shifts\n\n"
                 "ρ: Spearman of the minimum's fraction with H (σ 1 mm; H > 0 convex crown).\n")
        L.append(table(["cand", "letter", "pooled min f", "cols", "with min", "no min", "Q1, med, Q3", "IQR",
                        "ρ", "p", "pairs", "> 0.16", "> 0.32"],
                       [[c, d["Letter"], _g(d, "DarkestBand", "PooledInteriorMinimum", "Fraction"),
                         _g(d, "DarkestBand", "ColumnsWithProfile"), _g(d, "DarkestBand", "ColumnsWithMinimum"),
                         _g(d, "DarkestBand", "ColumnsWithProfileButNoMinimum"),
                         _g(d, "DarkestBand", "MinimumFraction_Q1_Median_Q3"), _g(d, "DarkestBand", "IQR"),
                         _g(d, "DarkestBand", "SpearmanWithH", "rho"), _g(d, "DarkestBand", "SpearmanWithH", "p"),
                         _g(d, "DarkestBand", "LevelShifts", "Pairs"),
                         _g(d, "DarkestBand", "LevelShifts", "ShareAbove0.16"),
                         _g(d, "DarkestBand", "LevelShifts", "ShareAbove0.32")] for c, d in nm if "DarkestBand" in d]))
        L.append("### Scale (τ candidates)\n")
        L.append(table(["cand", "letter", "|∇τ| p5, p50, p95", "depth/s at 1", "2", "3 mm (median)",
                        "n at 3", "depth at WM p5, p50, p95", "cols with event"],
                       [[c, d["Letter"], d.get("GradNorm_p5_p50_p95"),
                         _g(d, "DepthOverPathLength", "s1", "MedianRatio"),
                         _g(d, "DepthOverPathLength", "s2", "MedianRatio"),
                         _g(d, "DepthOverPathLength", "s3", "MedianRatio"),
                         _g(d, "DepthOverPathLength", "s3", "n"), d.get("DepthAtWM_p5_p50_p95"),
                         d.get("ColumnsWithDepthWM")] for c, d in nm if "EVDepth" in d]))
        L.append(edge_markdown(nm))
        rows = [[c, d["Letter"]] + [x["Median"] for x in d["AngleByWMFace"]["Bins"]]
                for c, d in nm if d.get("AngleByWMFace")]
        if rows:
            ref = next(d["AngleByWMFace"] for c, d in nm if d.get("AngleByWMFace"))
            L.append("### Median angle of ∇τ to n̂ (degrees) by distance from the WM-label face (mm; + inside WM)\n\n"
                     f"Reference n̂: {ref['Reference']} (data normal on the tissue of Ω), c ≥ 0.3; voxels within "
                     "1.3 mm of the patch with φ > 0; the label only bins. n per bin: "
                     f"{[x['n'] for x in ref['Bins']]} (for the first candidate listed).\n")
            L.append(table(["cand", "letter"] + [x["Bin"] for x in ref["Bins"]], rows))
        L.append("### Noise floor within the box (|difference| at patch voxels, mm or fraction)\n")
        L.append(table(["pair", "n", "p50, p90, p99, max"],
                       [[k, v["n"], v["p50_p90_p99_max"]] for k, v in B["NoiseFloor"].items()]))
        L.append("### Time and peak memory (run.json)\n")
        L.append(table(["cand", "letter", "run s", "parts (Counts)", "run GB", "D2 build + solves s",
                        "CG iterations", "columns s", "columns GB",
                        "field voxels"],
                       [[c, d["Letter"], _g(d, "Run", "Seconds"),
                         "; ".join(f"{k} {v}" for k, v in (_g(d, "Run", "SecondsParts") or {}).items()) or None,
                         _g(d, "Run", "PeakMemoryGB"), _g(d, "Run", "BuildPlusSolveSeconds"),
                         _g(d, "Run", "CGIterations"),
                         _g(d, "ColumnsRun", "Seconds"), _g(d, "ColumnsRun", "PeakMemoryGB"),
                         d.get("FieldVoxels")] for c, d in nm]))
    if "BoxVsLarge" in M:
        bl = M["BoxVsLarge"]
        L.append(f"## Box vs large box (|difference| at the box's patch voxels; offset {bl['Offset']})\n")
        L.append(table(["cand", "letter", "n", "p50, p90, p99, max"],
                       [[c, key[c], bl[c]["n"], bl[c]["p50_p90_p99_max"]] for c in CANDS if c in bl]))
    L.append("## D2 grid check (quoted from run.json, not computed here)\n")
    if M["GridCheckQuoted"]:
        L.append("```\n" + json.dumps(M["GridCheckQuoted"], indent=1, default=str)[:6000] + "\n```\n")
    else:
        L.append("Not run: no D2-grid directory exists.\n")
    L.append(cost_section(M, key))
    return "\n".join(L)


def edge_markdown(nm: list[tuple[str, Any]]) -> str:
    L = ["### Columns past the WM-label entry (columns file)\n\nStop reasons over all columns; reach = path "
         "past the entry (mm), over the columns with an entry.\n"]
    L.append(table(["cand", "letter", "start", "domain", "decrease", "tissue", "reach", "cap",
                    "reach p1, p5, p50", "reach < 1 mm"],
                   [[c, d["Letter"]] + [_g(d, "Reach", "StopReasons", k) for k in
                                        ("start", "domain", "decrease", "tissue", "reach", "cap")]
                    + [_g(d, "Reach", "P1_P5_P50"), _g(d, "Reach", "Below1mm")] for c, d in nm if "Reach" in d]))
    L.append("### Contrast edge: mean profile at the WM-label entry (raw echoes, −1 … +1 mm of path)\n\n"
             "Offsets in mm of path from the entry (+ = deeper). CNR = |WM − GM| / thermal σ of the echo.\n")
    rows = []
    for c, d in nm:
        ce = d.get("ContrastEdge")
        if not ce:
            continue
        for k in (1, 2, 3):
            e = ce["Echoes"][f"echo{k}"]
            rows.append([c, d["Letter"], k, e["GM"], e["WM"], e["Contrast"], e["ContrastToNoise"],
                         e["HalfOffsetMM"], e["Width10to90MM"], e["ColumnsInWMPlateau"], e["ColumnsFiniteAtPlus1mm"],
                         "yes" if ce.get("EchoUsed") == k else ""])
    L.append(table(["cand", "letter", "echo", "GM plateau", "WM plateau", "contrast", "CNR", "half offset",
                    "10–90 width", "cols in WM plateau", "cols finite at +1 mm", "used"], rows))
    L.append("### Contrast edge per column (half-level crossing within ± 0.6 mm of the entry)\n")
    L.append(table(["cand", "letter", "echo", "cols with entry", "no crossing", "one", "more than one",
                    "edge − entry p1, p5, p25, p50, p75, p95, p99 (mm)", "map"],
                   [[c, d["Letter"], _g(d, "ContrastEdge", "EchoUsed"), _g(d, "ContrastEdge", "ColumnsWithWMEvent"),
                     _g(d, "ContrastEdge", "Crossings", "None"), _g(d, "ContrastEdge", "Crossings", "One"),
                     _g(d, "ContrastEdge", "Crossings", "MoreThanOne"),
                     [_g(d, "ContrastEdge", "EdgeMinusEntryMM", f"p{k}") for k in (1, 5, 25, 50, 75, 95, 99)],
                     _g(d, "ContrastEdge", "Map")] for c, d in nm if "ContrastEdge" in d]))
    L.append("### Explained variance by depth, surface to the contrast edge + 0.5 mm (τ candidates)\n\n"
             "Same bins (0.08) and trend as the cortex-only table. n: samples counted.\n")
    rows = []
    for c, d in nm:
        e = d.get("EVDepthToEdge")
        if not e:
            continue
        rows.append([c, d["Letter"]] + [f"{_f(_g(e, f'{t}_echo{k}', 'EV'))} / {_f(_g(e, f'{t}_echo{k}', 'EVp'))}"
                                        for t in ("dt", "raw") for k in (1, 2, 3)]
                    + [_g(e, "dt_echo3", "n"), _g(e, "raw_echo3", "n"), e.get("ColumnsUsed"), e.get("ColumnsLeftOut")])
    L.append(table(["cand", "letter"] + [f"{t} e{k} EV / EVp" for t in ("dt", "raw") for k in (1, 2, 3)]
                   + ["n dt e3", "n raw e3", "columns", "left out"], rows))
    L.append("### Spread of the coordinate (−τ, or the fraction) at the entry, the contrast edge and the band\n\n"
             "p5, p25, p50, p75, p95; IQR / median. Band vs edge: least-squares slope of the band's coordinate on "
             "the edge's, Spearman ρ.\n")

    def five(x: Any) -> Any:
        return None if not x else [x["p5"], x["p25"], x["p50"], x["p75"], x["p95"], x["IQROverMedian"]]
    L.append(table(["cand", "letter", "at entry", "at edge", "at band", "band vs edge slope", "ρ", "p", "n"],
                   [[c, d["Letter"], five(_g(d, "CoordinateSpreads", "AtEntry")),
                     five(_g(d, "CoordinateSpreads", "AtEdge")), five(_g(d, "CoordinateSpreads", "AtBand")), _g(d, "CoordinateSpreads", "BandVsEdge", "Slope"),
                     _g(d, "CoordinateSpreads", "BandVsEdge", "SpearmanRho"),
                     _g(d, "CoordinateSpreads", "BandVsEdge", "SpearmanP"),
                     _g(d, "CoordinateSpreads", "BandVsEdge", "n")] for c, d in nm if "CoordinateSpreads" in d]))
    return "\n".join(L)


def cost_section(M: dict[str, Any], key: dict[str, str]) -> str:
    """Arithmetic only, from the box's run records."""
    B = M["Boxes"].get("box")
    if B is None:
        return ""
    vox_mm3 = 0.16028 * 0.16 * 0.16028
    r50 = vox_mm3 / 0.05 ** 3
    per_cm3_50 = 1000 / 0.05 ** 3
    box_vox = 165 ** 3
    s = ["## Cost at 50 µm (arithmetic from the runs; no new measurement)\n",
         f"A voxel here is {vox_mm3:.5f} mm³; at 50 µm one is 1.25e-4 mm³, so one voxel here is {r50:.2f} "
         f"voxels at 50 µm, and 1 cm³ is {per_cm3_50:.3g} voxels. The box has {box_vox} voxels. Linear "
         "scaling is assumed for both columns (time per field voxel; peak memory per box voxel, which includes "
         "the Python process and every array the run held, so it is a ceiling, not a per-voxel need). Time: "
         "the run's total Seconds is used (for D2, the larger of it and BuildSeconds + the solves' Seconds), including its code checks (the parts are in the time table); a D2 stage's row holds that stage's solves only, not the "
         "stages before it that it starts from; D2c-fromD1's Seconds is its whole run (stages a–c from D1). For "
         "the 2 × 179.7 cm³ of cortex label (the first look's right hemisphere, doubled) the per-cm³ figures "
         "are × 359.4; Ω is larger than the cortex label, so that is low for Ω.\n",
         "What a block needs from its neighbours, by analysis: D0: the mesh faces within 5 mm (halo 5 mm). "
         "R1: D0 and the distance to WM (halo up to the thickness). R2: a global Laplace solve (CG; "
         "per iteration a 1-voxel halo, iterations global). D1: a sequential heap march (N log N; a block "
         "needs the arrival times upstream of it, no fixed halo). D2a–c: CG on the normal equations "
         "(per iteration a 1-voxel halo for the pull and alignment, 2 voxels for the Hessian terms of "
         "D2b, D2c; iterations global).\n"]
    rows = []
    for c in CANDS:
        d = B["Candidates"].get(c)
        if d is None or _g(d, "Run", "Seconds") is None:
            continue
        sec, gb, nv = d["Run"]["Seconds"], d["Run"]["PeakMemoryGB"], d.get("FieldVoxels") or 0
        sec = max(sec, d["Run"].get("BuildPlusSolveSeconds") or 0)
        spv = sec / nv if nv else None
        bpv = gb * 2 ** 30 / box_vox if gb else None
        rows.append([c, key[c], sec, nv, f"{spv * 1e6:.3g}" if spv else None,
                     f"{spv * per_cm3_50 / 3600:.3g}" if spv else None,
                     f"{bpv:.3g}" if bpv else None,
                     f"{bpv * per_cm3_50 / 2 ** 30:.3g}" if bpv else None])
    s.append(table(["cand", "letter", "run s", "field voxels", "µs / field voxel", "h per cm³ at 50 µm",
                    "peak B / box voxel", "GB per cm³ at 50 µm"], rows))
    return "\n".join(s)


if __name__ == "__main__":
    if len(sys.argv) not in (6, 7):
        sys.exit(__doc__)
    if len(sys.argv) == 7:
        CANDS.extend(x for x in sys.argv[6].split(",") if x)
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], Path(sys.argv[5]))
