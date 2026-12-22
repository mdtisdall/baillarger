"""Work item 3 of docs/plans/patch-outside-in.md: the columns, the flat map and
the unfolded volume of a τ candidate ("Step 2: τ", "Columns and the unfolded
volume").

    patch_columns.py BOX_DIR SURFACE_DIR CAND_DIR [CAND_DIR ...] [--end-depth D]

--end-depth D (D3's trace end, work item 4; τ candidates only): the stop rules
are replaced by a rule that reads no label. A column goes until its depth
(−τ) reaches D (that step kept: "end"), or to the first decrease of its depth
(tolerance 0, anywhere along the path: "decrease"), or to the edge of the
field's domain ("domain"); PATH_MAX_MM still caps it ("cap"). There is no
"tissue" or "reach" stop. The WM event is still recorded (the first step whose
nearest voxel is WM) for the entry profile, but it stops nothing. The output
goes to CAND_DIR/columns-end<D>/ (not columns/, which keeps item 3's
default), with the unfolded volume's path position at each step of depth
(unfold_xyz: box voxel coordinates, first crossing as the echoes; NaN where
the echoes are) for D3's write-back. Without the option, item 3's rules below.

--start-snap-mm T (with --end-depth only; D3's columns): a column whose start
value |τ_start| is at most T (D2's FIX_MM, 0.008) has its start coordinate
set to 0, so the unfolded volume has a sample at u = 0 there, with the echoes
at the start point. The output goes to columns-end<D>-u0/; the values set to 0
are recorded (start_snapped, start_value_before_snap).

BOX_DIR: a crop set of item 1 (patch_lib.load_box). SURFACE_DIR: a surface
candidate of item 2 (field.nii.gz, surface_step-NNN.surf.gii). CAND_DIR: a τ
candidate of item 3, item-3/<S>/<box>/<cand>, holding tau.nii.gz (kind "tau")
or fraction.nii.gz (R1, R2: kind "fraction"). Each CAND_DIR gets
columns/columns.npz, columns/columns.json and a progress figure
CAND_DIR/../../figures/unfold-<cand>-<box>.png (item-3/<S>/figures/).

The tracer (new code). A column starts at each vertex of the surface's disc
(patch_surface_lib.disc, 5 mm; the flat map's patch vertices, so a vertex that
the disc splits gives one column per copy). It follows the direction in which
the coordinate deepens: −∇τ for τ (depth = −τ rises), +∇f for a fraction f
(f rises inward, from 0 at the outer surface). Steps are midpoint (RK2) steps
of STEP_MM path length along the unit direction (in scanner mm). The WM event
(the label entry) is the first step whose nearest voxel has a WM label; it is
only the place from which the reach past the boundary is counted. A column
stops, with its reason (stop_reason, STOP_REASONS):
- "domain": the field, or its trilinear gradient, is NaN at a step's midpoint
  or end (the edge of Ω, beyond the continuation, or beyond the box:
  map_coordinates' cval is NaN);
- "decrease": after the WM event, the first step whose depth (−τ, or the
  fraction) is below the previous step's (tolerance 0); that step is not kept;
- "tissue": after the WM event, the first step outside the surface (trilinear
  φ < 0); that step is not kept;
- "reach": REACH_MM of path past the WM event (the last step kept);
- "cap": PATH_MAX_MM of path (a column with no WM event ends here or at one of
  the reasons above);
- "start": no valid start (see below); the column is its start only.
"decrease" and "tissue" apply only past the WM event, so the samples up to the
event are the same as those of a trace without them (the measures on the
cortex stay comparable). The reach past the event (reach_mm) is recorded per
column; NaN without a WM event. The gradient is trilinear from voxel gradients: central
differences of the continued field (one-sided where one neighbour is NaN; see
voxel_gradient),
per voxel index, mapped to mm by the affine. For this only, τ is continued two
voxels outside the surface as + the distance to it (patch_tau_lib.
continue_outside) and a fraction by its nearest value (continue_nearest). The
coordinate recorded at each step is the trilinear value of that continued
field.

Along each column the raw echoes are also kept at fixed path offsets from the
WM event (entry_offsets, ENTRY_BEFORE_MM before to REACH_MM after, step
STEP_MM): entry_echoes (nc, K, 3) and the depth there, entry_depth (nc, K);
NaN where the column has no such step (patch_tau_measures.py reads them for
the contrast edge).

The start. A column starts at its vertex when the start is valid there: the
continued field and the direction (its trilinear gradient) are both finite.
Where they are not (an interpolation corner lies outside the field's domain,
for example next to a lone convex tissue voxel), the start moves along the
vertex's normal into the tissue (patch_surface_lib.Surface.normals) in steps
of STEP_MM, and the column starts at the first valid position. The maximum
move is the box's voxel diagonal (√3 × the largest voxel size, about 0.28 mm:
one trilinear cell). A column that has no valid start within it keeps the
vertex as its start, stops at step 0 and is counted. Each column records
whether its start moved (start_moved) and by how far (start_shift_mm). The
coordinate recorded is still the field's value at each sample, so a moved
start does not begin at depth 0.

Monotone: the coordinate's depth (−τ, or the fraction) must not decrease from
one step to the next along the valid steps; tolerance 0. Two counts: monotone
(between the start and the WM event, the WM event's step included; the whole
column if it has no WM event) and monotone_full_path (every valid step, also
past the WM event: the count of the first runs).

The unfolded volume: the samples along a column (trilinear echoes, raw and
with the trend removed: log echo minus orient.local_level over the cortex
label dilated by DILATE_MM, σ = orient.SIGMA; the trend is NaN outside that
mask) are interpolated at equal steps of the coordinate. A step's value is
taken at the first crossing of that coordinate value along the path (linear
between the two steps that bracket it), so a column that is not monotone has
a defined value. Steps below the column's starting coordinate or beyond its
largest coordinate are NaN.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import patch_lib as PL
import patch_surface_lib as SL
import patch_tau_lib as TL
from baillarger import orient as O
from baillarger.viewer.flatmap import distortion, patch_flat_map

#: the tracer's step (mm of path length) and its longest path (mm)
STEP_MM = 0.04
PATH_MAX_MM = 8.0
#: path past the WM event: the contrast-edge window (0.6 mm) plus the measures'
#: margin past the edge (0.5 mm) plus one step, rounded up
REACH_MM = 1.2
#: the entry profile starts this far before the WM event (path)
ENTRY_BEFORE_MM = 1.0
STOP_REASONS = ("start", "domain", "decrease", "tissue", "reach", "cap", "end")
#: the unfolded volume's steps: depth (mm) for τ, fraction for R1/R2 and the thickness fraction
DEPTH_STEP = 0.04
DEPTH_TOP = 6.0
FRAC_N = 60
#: the flat grid of the views (mm); nearest column within GRID_MM
GRID_MM = 0.16
#: continuation outside the surface (voxels)
CONT_VOX = 2


# ------------------------------------------------------------------ fields

def load_coordinate(cand: Path) -> tuple[str, np.ndarray]:
    if (cand / TL.TAU).exists():
        return "tau", TL.read_field(cand, TL.TAU).astype(np.float64)
    if (cand / TL.FRACTION).exists():
        return "fraction", TL.read_field(cand, TL.FRACTION).astype(np.float64)
    raise FileNotFoundError(f"{cand}: no {TL.TAU} or {TL.FRACTION}")


def continued(kind: str, f: np.ndarray, surf: TL.Surf) -> np.ndarray:
    dom = np.isfinite(f)
    if kind == "tau":
        return TL.continue_outside(f, surf, SimpleNamespace(mask=dom), CONT_VOX)  # type: ignore[arg-type]
    return TL.continue_nearest(f, dom, CONT_VOX)


def voxel_gradient(f: np.ndarray) -> np.ndarray:
    """(3, *shape) per voxel index: the central difference where both
    neighbours along the axis are finite; the one-sided difference where only
    one is (the plan's "a derivative there is one-sided" at Ω's edges); NaN
    where neither is or the voxel is NaN.

    Central differences alone leave the trilinear gradient NaN at 4571 of the
    11649 starts of R2 on S0/box (first run): a cell corner of a surface point
    can be two 6-connected steps from the domain, and its outer neighbour is
    then beyond the two-voxel continuation."""
    g = np.full((3,) + f.shape, np.nan)
    for a in range(3):
        fp, fm = PL.shift(f, a, 1), PL.shift(f, a, -1)
        c = 0.5 * (fp - fm)
        g[a] = np.where(np.isfinite(c), c, np.where(np.isfinite(fp), fp - f, f - fm))
    return g


def trilinear(vols: list[np.ndarray], p: np.ndarray) -> np.ndarray:
    """(len(vols), n) trilinear values at box voxel coordinates p (n, 3)."""
    c = p.T
    return np.stack([ndi.map_coordinates(v, c, order=1, mode="constant", cval=np.nan, prefilter=False)
                     for v in vols])


# ------------------------------------------------------------------ the tracer

def trace(x0_vox: np.ndarray, fc: np.ndarray, grad: np.ndarray, A: np.ndarray, sign: float,
          wm: np.ndarray, phi: np.ndarray, end_depth: float | None = None) -> dict[str, np.ndarray]:
    """Midpoint steps along sign * ∇f (unit in mm). A: 3x3 voxel -> mm. The
    stop rules: see the module docstring (end_depth: the label-free end of
    --end-depth). sign * coord is the depth."""
    Ai = np.linalg.inv(A)
    AiT = Ai.T  # ∇_mm = Ai^T ∇_ijk
    ns = int(round(PATH_MAX_MM / STEP_MM)) + 1
    reach_steps = int(round(REACH_MM / STEP_MM))
    nc = len(x0_vox)
    gl = [grad[0], grad[1], grad[2]]
    code = {k: i for i, k in enumerate(STOP_REASONS)}

    def direction(p: np.ndarray) -> np.ndarray:
        gi = trilinear(gl, p).T                 # (n, 3) per voxel index
        gm = gi @ AiT.T                         # mm^-1 along scanner axes
        nrm = np.linalg.norm(gm, axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            d_mm = sign * gm / nrm
        d_mm[~(nrm[:, 0] > 0)] = np.nan
        return d_mm @ Ai.T * STEP_MM            # a step in voxel coordinates

    path = np.full((nc, ns, 3), np.nan)
    coord = np.full((nc, ns), np.nan)
    path[:, 0] = x0_vox
    coord[:, 0] = trilinear([fc], x0_vox)[0]
    alive = np.isfinite(coord[:, 0])
    reason = np.full(nc, code["cap"], np.int8)
    reason[~alive] = code["start"]
    entry = np.where(alive & PL.nearest(wm, x0_vox).astype(bool), 0, -1).astype(np.int64)
    stop = np.zeros(nc, np.int64)
    for i in range(1, ns):
        idx = np.flatnonzero(alive)
        if not idx.size:
            break
        p = path[idx, i - 1]
        k1 = direction(p)
        pm = p + 0.5 * k1
        k2 = direction(pm)
        q = p + k2
        cq = trilinear([fc], q)[0]
        ok = np.isfinite(k1).all(1) & np.isfinite(k2).all(1) & np.isfinite(cq)
        reason[idx[~ok]] = code["domain"]
        alive[idx[~ok]] = False
        idx, q, cq = idx[ok], q[ok], cq[ok]
        past = entry[idx] >= 0 if end_depth is None else np.ones(len(idx), bool)
        with np.errstate(invalid="ignore"):
            dec = past & (sign * cq < sign * coord[idx, i - 1])
            out = past & ~dec & (trilinear([phi], q)[0] < 0)
        if end_depth is not None:
            out[:] = False
        reason[idx[dec]] = code["decrease"]
        reason[idx[out]] = code["tissue"]
        alive[idx[dec | out]] = False
        keep = ~(dec | out)
        idx, q, cq = idx[keep], q[keep], cq[keep]
        path[idx, i] = q
        coord[idx, i] = cq
        stop[idx] = i
        new = (entry[idx] < 0) & PL.nearest(wm, q).astype(bool)
        entry[idx[new]] = i
        if end_depth is None:
            done = (entry[idx] >= 0) & (i - entry[idx] >= reach_steps)
            reason[idx[done]] = code["reach"]
        else:
            done = sign * cq >= end_depth
            reason[idx[done]] = code["end"]
        alive[idx[done]] = False
    return dict(path=path, coord=coord, stop=stop, alive_at_end=alive, stop_reason=reason, entry=entry)


def start_points(x0_vox: np.ndarray, n_mm: np.ndarray, fc: np.ndarray, grad: np.ndarray,
                 A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The valid starts (see the module docstring): (starts in box voxels,
    the move in mm; 0 where the vertex is valid, NaN where no position within
    the maximum is)."""
    Ai = np.linalg.inv(A)
    vox_mm = np.linalg.norm(A, axis=0)
    max_mm = float(np.sqrt(3.0) * vox_mm.max())
    gl = [grad[0], grad[1], grad[2]]
    n_vox = n_mm @ Ai.T

    def valid(p: np.ndarray) -> np.ndarray:
        c = trilinear([fc], p)[0]
        g = trilinear(gl, p).T @ Ai
        nrm = np.linalg.norm(g, axis=1)
        return np.isfinite(c) & np.isfinite(g).all(1) & (nrm > 0)

    x = x0_vox.copy()
    shift = np.full(len(x0_vox), np.nan)
    ok = valid(x0_vox)
    shift[ok] = 0.0
    for k in range(1, int(np.floor(max_mm / STEP_MM + 1e-9)) + 1):
        todo = np.flatnonzero(np.isnan(shift))
        if not todo.size:
            break
        q = x0_vox[todo] + k * STEP_MM * n_vox[todo]
        v = valid(q)
        x[todo[v]] = q[v]
        shift[todo[v]] = k * STEP_MM
    return x, shift


def first_crossing(c: np.ndarray, vals: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Per column: vals (nc, ns, E) at the coordinate values targets, at the
    first crossing along the path (c: nc, ns, rising direction; NaN after the
    stop). Returns (nc, nt, E); NaN below the start or beyond the largest."""
    nc, ns = c.shape
    E = vals.shape[2]
    out = np.full((nc, len(targets), E), np.nan)
    cc = np.where(np.isfinite(c), c, -np.inf)
    runmax = np.maximum.accumulate(cc, axis=1)          # first index where c >= t
    for j, t in enumerate(targets):
        hit = runmax >= t
        any_hit = hit.any(1)
        k = np.argmax(hit, axis=1)
        rows = np.flatnonzero(any_hit)
        kk = k[rows]
        at0 = kk == 0
        # the start: only an exact hit (t equal to the start's coordinate)
        r0 = rows[at0]
        eq = c[r0, 0] == t
        out[r0[eq], j] = vals[r0[eq], 0]
        r = rows[~at0]
        kr = kk[~at0]
        c1, c0 = c[r, kr], c[r, kr - 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            w = np.where(c1 > c0, (t - c0) / (c1 - c0), 1.0)
        w = np.clip(w, 0.0, 1.0)[:, None]
        out[r, j] = (1 - w) * vals[r, kr - 1] + w * vals[r, kr]
    _ = (ns, E)
    return out


# ------------------------------------------------------------------ the trend

def level_cache(box: PL.PatchBox, path: Path) -> np.ndarray:
    """orient.local_level (3, *shape) over the cortex label dilated by
    DILATE_MM, σ = orient.SIGMA; cached at path (written atomically)."""
    if path.exists():
        z = np.load(path)
        if z["level"].shape[1:] == box.shape:
            return np.asarray(z["level"], np.float64)
    dc = ndi.distance_transform_edt(~box.cortex, sampling=box.vox)
    ctx = dc <= TL.DILATE_MM + 1e-6
    lv = O.local_level(box.echoes.astype(np.float64), ctx, O.SIGMA, box.vox)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.tmp-{os.getpid()}.npz")
    np.savez(tmp, level=lv.astype(np.float32), mask=ctx, sigma_mm=O.SIGMA, dilate_mm=TL.DILATE_MM)
    os.replace(tmp, path)
    return np.asarray(lv, np.float64)


# ------------------------------------------------------------------ the flat grid

def flat_grid(uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lo = np.floor(uv.min(0) / GRID_MM) * GRID_MM
    hi = np.ceil(uv.max(0) / GRID_MM) * GRID_MM
    gu = np.round(np.arange(lo[0], hi[0] + GRID_MM / 2, GRID_MM), 6)
    gv = np.round(np.arange(lo[1], hi[1] + GRID_MM / 2, GRID_MM), 6)
    U, V = np.meshgrid(gu, gv, indexing="ij")
    d, j = cKDTree(uv).query(np.stack([U.ravel(), V.ravel()], 1))
    col = np.where(d <= GRID_MM, j, -1).reshape(U.shape)
    return gu, gv, col.astype(np.int64)


# ------------------------------------------------------------------ the figure

def figure(z: dict[str, Any], path: Path, title: str, cand_name: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gu, gv, gc = z["grid_u"], z["grid_v"], z["grid_col"]
    iu0 = int(np.argmin(np.abs(gu)))
    iv0 = int(np.argmin(np.abs(gv)))
    sections = [("u (v = 0)", gu, gc[:, iv0]), ("v (u = 0)", gv, gc[iu0, :])]
    uc = z["u_coord"]
    tau = z["kind"] == "tau"
    fig, axs = plt.subplots(2, 2, figsize=(14, 9), squeeze=False)
    for r, (name, x, cols) in enumerate(sections):
        for c, e in enumerate((1, 2)):
            img = np.full((len(uc), len(x)), np.nan)
            ok = cols >= 0
            img[:, ok] = z["unfold_dt"][cols[ok], :, e].T
            p = axs[r, c]
            fin = img[np.isfinite(img)]
            vmin, vmax = (np.percentile(fin, [1, 99]) if fin.size else (0, 1))
            dx = x[1] - x[0] if len(x) > 1 else GRID_MM
            du = uc[1] - uc[0]
            im = p.imshow(img, origin="upper", aspect="auto", cmap="gray", vmin=vmin, vmax=vmax,
                          extent=[x[0] - dx / 2, x[-1] + dx / 2, uc[-1] + du / 2, uc[0] - du / 2],
                          interpolation="nearest")
            if tau:
                dw = np.full(len(x), np.nan)
                dw[ok] = z["depth_wm"][cols[ok]]
                p.plot(x, dw, ".", color="orange", ms=3, label="WM event")
                p.legend(loc="lower right", fontsize=7)
            p.set_xlabel(f"flat {name}, mm")
            p.set_ylabel(TL.tau_axis_label(cand_name) if tau else "fraction")
            p.set_title(f"section along {name}: echo {e + 1}, trend removed", fontsize=10)
            plt.colorbar(im, ax=p, fraction=0.03)
    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=70)
    plt.close()
    return path


# ------------------------------------------------------------------ one candidate

def pct(x: np.ndarray, q: list[float]) -> list[float] | None:
    x = x[np.isfinite(x)]
    return [round(float(v), 4) for v in np.percentile(x, q)] if x.size else None


def run_candidate(cand: Path, box: PL.PatchBox, surf: TL.Surf, flat: dict[str, Any], dist: dict[str, Any],
                  level: np.ndarray, det: np.ndarray, boxname: str, args: list[str],
                  normals: np.ndarray, end_depth: float | None = None,
                  snap_mm: float | None = None) -> dict[str, Any]:
    t0 = time.time()
    kind, f = load_coordinate(cand)
    fc = continued(kind, f, surf)
    grad = voxel_gradient(fc)
    sign = -1.0 if kind == "tau" else 1.0
    orig = flat["orig"]
    xyz0 = surf.V_mm[orig]
    x0, shift = start_points(surf.V_vox[orig], normals[orig], fc, grad, box.affine[:3, :3])
    moved = np.isfinite(shift) & (shift > 0)
    if end_depth is not None and kind != "tau":
        raise SystemExit("--end-depth is for τ candidates only")
    tr = trace(x0, fc, grad, box.affine[:3, :3], sign, box.wm, surf.phi.astype(np.float64), end_depth)
    path, coord, stop = tr["path"], tr["coord"], tr["stop"]
    nc, ns = coord.shape
    snapped = np.zeros(nc, bool)
    before = coord[:, 0].copy()
    if snap_mm is not None:
        if end_depth is None:
            raise SystemExit("--start-snap-mm needs --end-depth")
        snapped = np.isfinite(before) & (np.abs(before) <= snap_mm)
        coord[snapped, 0] = 0.0
    s = np.round(np.arange(ns) * STEP_MM, 6)

    # the WM event
    valid = np.isfinite(path[..., 0])
    inwm = np.zeros((nc, ns), bool)
    inwm[valid] = PL.nearest(box.wm, path[valid])
    has = inwm.any(1)
    wm_step = np.where(has, np.argmax(inwm, 1), -1).astype(np.int64)
    if not np.array_equal(wm_step, tr["entry"]):
        raise RuntimeError("the tracer's WM event differs from the path's")
    reason = tr["stop_reason"]
    reach = np.where(has, (stop - wm_step) * STEP_MM, np.nan)

    # monotone, tolerance 0: depth (−τ) or the fraction does not decrease;
    # monotone: up to the WM event (whole column without one); _full_path: every step
    deep = -coord if kind == "tau" else coord
    dd = np.diff(deep, axis=1)
    neg = np.where(np.isfinite(dd), -dd, -np.inf)
    back_full = np.maximum(neg.max(1), 0.0)
    monotone_full = back_full <= 0.0
    last = np.where(has, wm_step, ns - 1)                  # last step counted
    upto = np.arange(ns - 1)[None, :] < last[:, None]     # diff k spans steps k, k+1
    back = np.maximum(np.where(upto, neg, -np.inf).max(1), 0.0)
    monotone = back <= 0.0

    # samples along the path
    vals = np.full((nc, ns, 6), np.nan)
    pv = path[valid]
    vals[valid, :3] = trilinear([box.echoes[e].astype(np.float64) for e in range(3)], pv).T
    vals[valid, 3:] = trilinear([det[e] for e in range(3)], pv).T

    # raw echoes and depth at fixed path offsets from the WM event
    k_before = int(round(ENTRY_BEFORE_MM / STEP_MM))
    k_after = int(round(REACH_MM / STEP_MM))
    offs = np.arange(-k_before, k_after + 1)
    rows = np.flatnonzero(has)
    kk = wm_step[rows][:, None] + offs[None, :]
    inside = (kk >= 0) & (kk < ns)
    kc = np.clip(kk, 0, ns - 1)
    entry_echoes = np.full((nc, len(offs), 3), np.nan)
    entry_depth = np.full((nc, len(offs)), np.nan)
    entry_echoes[rows] = np.where(inside[..., None], vals[rows[:, None], kc, :3], np.nan)
    entry_depth[rows] = np.where(inside, deep[rows[:, None], kc], np.nan)

    out: dict[str, Any] = dict(vertex=orig.astype(np.int64), xyz0=xyz0, uv=flat["uv"], s=s,
                               path=path.astype(np.float32), coord=coord.astype(np.float32), stop=stop,
                               wm_step=wm_step, monotone=monotone, coord_backstep=back.astype(np.float32),
                               monotone_full_path=monotone_full,
                               coord_backstep_full_path=back_full.astype(np.float32),
                               start_moved=moved, start_shift_mm=shift.astype(np.float32),
                               kind=np.array(kind), stop_reason=reason, stop_reasons=np.array(STOP_REASONS),
                               reach_mm=reach.astype(np.float32),
                               entry_offsets=np.round(offs * STEP_MM, 6),
                               entry_echoes=entry_echoes.astype(np.float32),
                               entry_depth=entry_depth.astype(np.float32))
    frac_steps = np.round(np.arange(FRAC_N + 1) / FRAC_N, 9)
    if kind == "tau":
        u = np.round(np.arange(0, DEPTH_TOP + DEPTH_STEP / 2, DEPTH_STEP), 6)
        uf = first_crossing(deep, vals, u)
        if end_depth is not None:
            ux = first_crossing(deep, np.where(np.isfinite(vals[..., :1]), path, np.nan), u)
            ux[~np.isfinite(uf[..., :3]).all(-1)] = np.nan
            out.update(unfold_xyz=ux.astype(np.float32), end_depth=np.float64(end_depth),
                       start_snapped=snapped, start_value_before_snap=before.astype(np.float32))
        depth_wm = np.where(has, deep[np.arange(nc), np.maximum(wm_step, 0)], np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            fr = deep / depth_wm[:, None]
        uff = first_crossing(fr, vals, frac_steps)
        out.update(depth_wm=depth_wm, f_steps=frac_steps, unfold_f=uff[..., :3].astype(np.float32),
                   unfold_f_dt=uff[..., 3:].astype(np.float32))
    else:
        u = frac_steps
        uf = first_crossing(deep, vals, u)
    out.update(u_coord=u, unfold=uf[..., :3].astype(np.float32), unfold_dt=uf[..., 3:].astype(np.float32))
    gu, gv, gc = flat_grid(flat["uv"])
    out.update(grid_u=gu, grid_v=gv, grid_col=gc)

    od = cand / ("columns" if end_depth is None
                 else f"columns-end{end_depth:g}" + ("-u0" if snap_mm is not None else ""))
    od.mkdir(parents=True, exist_ok=True)
    tmp = od / f"columns.tmp-{os.getpid()}.npz"
    np.savez_compressed(tmp, **out)
    os.replace(tmp, od / "columns.npz")

    figdir = cand.parent.parent / "figures"
    sfx = "" if end_depth is None else f"-end{end_depth:g}" + ("-u0" if snap_mm is not None else "")
    figp = figure(out, figdir / f"unfold-{cand.name}{sfx}-{boxname}.png",
                  f"{cand.parent.parent.name} / {boxname} / {cand.name}: unfolded sections through the centre",
                  cand.name)

    plen = stop * STEP_MM
    reason_len = int((stop == ns - 1).sum())
    rr = reach[has]
    start = deep[:, 0]
    rec: dict[str, Any] = dict(
        Script=Path(sys.argv[0]).name, Arguments=args, Candidate=cand.name, Box=boxname, Kind=kind,
        Direction=("−∇τ (depth = −τ rises)" if kind == "tau" else "+∇f (the fraction rises inward)"),
        Settings=dict(step_mm=STEP_MM, path_max_mm=PATH_MAX_MM, reach_mm=REACH_MM, end_depth=end_depth,
                      stops=("domain; past the WM event: decrease (tolerance 0), tissue (trilinear φ < 0); "
                             "reach; cap" if end_depth is None else
                             f"label-free: end (depth ≥ {end_depth}), decrease anywhere (tolerance 0), "
                             "domain; cap"), integrator="midpoint (RK2)", continuation_vox=CONT_VOX,
                      continuation=("+distance to the surface (continue_outside)" if kind == "tau"
                                    else "nearest value (continue_nearest)"),
                      gradient="central differences per voxel index of the continued field (one-sided where one "
                               "neighbour is NaN), trilinear, "
                               "mapped to mm by the affine",
                      monotone_tolerance=0.0,
                      monotone="non_monotone_to_wm: start to the WM event (whole column without one); "
                               "non_monotone_full_path: every valid step",
                      start=f"vertex; if the field or its gradient is NaN there, along the inward vertex normal "
                            f"in steps of {STEP_MM} mm up to the voxel diagonal "
                            f"({np.sqrt(3) * np.linalg.norm(box.affine[:3, :3], axis=0).max():.4f} mm)", wm="nearest voxel's label in patch_lib.WM_LABELS",
                      unfold=(f"depth 0..{DEPTH_TOP:g} step {DEPTH_STEP} mm; thickness fraction 0..1 step 1/60" if kind == "tau"
                              else "fraction 0..1 step 1/60"),
                      unfold_rule="first crossing along the path, linear between the bracketing steps; "
                                  "NaN below the start's coordinate or beyond the column's largest",
                      trend=f"log echo − orient.local_level (σ = {O.SIGMA} mm) over cortex dilated "
                            f"{TL.DILATE_MM} mm; NaN outside that mask",
                      grid_mm=GRID_MM),
        Counts=dict(
            columns=int(nc),
            start_snapped=int(snapped.sum()),
            start_value_snapped_p0_p5_p50_p95_p100=pct(before[snapped], [0, 5, 50, 95, 100]),
            start_value_not_snapped_abs_p0_p50=pct(np.abs(before[~snapped]), [0, 50]),
            disc_vertices_unique=int(np.unique(orig).size),
            non_monotone_to_wm=int((~monotone).sum()),
            backstep_p50_p95_max_nonmonotone_to_wm=pct(back[~monotone], [50, 95, 100]),
            non_monotone_full_path=int((~monotone_full).sum()),
            backstep_p50_p95_max_nonmonotone_full_path=pct(back_full[~monotone_full], [50, 95, 100]),
            starts_moved=int(moved.sum()),
            start_shift_mm_p50_p90_max_moved=pct(shift[moved], [50, 90, 100]),
            starts_failed=int((~np.isfinite(shift)).sum()),
            wm_events=int(has.sum()),
            no_wm_event=int((~has).sum()),
            columns_full_length=reason_len,
            columns_stopped_early=int(nc - reason_len),
            stop_reasons={k: int((reason == i).sum()) for i, k in enumerate(STOP_REASONS)},
            stop_reasons_with_wm_event={k: int(((reason == i) & has).sum()) for i, k in enumerate(STOP_REASONS)},
            reach_past_wm_mm_p1_p5_p50=pct(rr, [1, 5, 50]),
            reach_past_wm_below_1mm=int((rr < 1.0 - 1e-9).sum()),
            no_start_value=int((~np.isfinite(coord[:, 0])).sum()),
            path_length_p5_p50_p95=pct(plen, [5, 50, 95]),
            start_coordinate_p5_p50_p95=pct(start, [5, 50, 95]),
            end_coordinate_p5_p50_p95=pct(deep[np.arange(nc), stop], [5, 50, 95]),
            depth_wm_p5_p50_p95=(pct(out["depth_wm"], [5, 50, 95]) if kind == "tau" else None),
            wm_path_length_p5_p50_p95=pct(np.where(has, wm_step * STEP_MM, np.nan), [5, 50, 95]),
            unfold_dt_finite_share=round(float(np.isfinite(out["unfold_dt"][..., 1]).mean()), 4),
            unfold_finite_share=round(float(np.isfinite(out["unfold"][..., 1]).mean()), 4),
            grid_shape=list(gc.shape),
            grid_cells_with_column=int((gc >= 0).sum()),
        ),
        Distortion=dist,
        FlatMap=dict(boundary_loops=int(flat["boundary_loops"]), v0=int(orig[0])),
        Figure=str(figp),
        Seconds=round(time.time() - t0, 2),
    )
    import resource

    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rec["PeakMemoryGB_process_so_far"] = round((r if sys.platform == "darwin" else r * 1024) / 2**30, 3)
    (od / "columns.json").write_text(json.dumps(rec, indent=1, default=PL._json))
    print(json.dumps({k: rec[k] for k in ("Candidate", "Box", "Kind", "Counts", "Distortion", "Seconds")},
                     default=PL._json), flush=True)
    return rec


def main(argv: list[str]) -> None:
    end_depth = None
    snap_mm = None
    if "--start-snap-mm" in argv:
        k = argv.index("--start-snap-mm")
        snap_mm = float(argv[k + 1])
        argv = argv[:k] + argv[k + 2:]
    if "--end-depth" in argv:
        k = argv.index("--end-depth")
        end_depth = float(argv[k + 1])
        argv = argv[:k] + argv[k + 2:]
    if len(argv) < 3:
        raise SystemExit(__doc__)
    box_dir, surf_dir = Path(argv[0]), Path(argv[1])
    cands = [Path(a) for a in argv[2:]]
    t0 = time.time()
    box = PL.load_box(box_dir)
    surf = TL.load_surface(surf_dir, box)
    s = SL.read_surface(surf_dir, box)
    d = SL.disc(s, box)
    G, vf = SL.mesh_graph_of(s, box)
    flat = patch_flat_map(s.V_mm, s.F, G, vf, d.v0, SL.DISC_MM, "lscm")
    if not np.array_equal(np.sort(np.unique(flat["orig"])), np.sort(np.unique(d.orig))):
        print("note: flat map's vertices differ from the disc's", flush=True)
    dist = distortion(flat)
    print(f"box loaded, disc {len(flat['orig'])} patch vertices, {time.time() - t0:.1f} s", flush=True)
    boxname = box_dir.name
    for c in cands:
        item3 = c.parent.parent.parent
        level = level_cache(box, item3 / boxname / "level.npz")
        det = O.log_echo(box.echoes.astype(np.float64)) - level
        run_candidate(c, box, surf, flat, dist, level, det, boxname, argv, s.normals, end_depth, snap_mm)
        del det
    print(f"total {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
