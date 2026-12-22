"""The conventions of the plan "One patch, from the outside in"
(docs/plans/patch-outside-in.md, "Conventions and inputs"), as code that the
patch's scripts share: the boxes and their crops, the labels and the tissue,
the run record, sampling, the three-point derivative next to a surface, and
the plane and sphere fields of the code checks.

Later items do not change this file; what they need in addition goes into
their own lib file.

Indices (i, j, k) of the whole hemisphere's grid are "grid" voxels; arrays of
a run are on a box's grid, whose voxel (0, 0, 0) is the box's lo (crop/1).
"""

from __future__ import annotations

import json
import resource
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from baillarger import crop as C
from baillarger.labels import CORTEX_LABEL, FILLED_LABELS, OUTSIDE

# ------------------------------------------------------------------ constants

#: the whole hemisphere's grid
GRID_SHAPE = (700, 384, 1148)
#: half widths of the boxes, voxels: the box, the larger box, the small box of
#: D2's grid check
HALF = {"box": 82, "large": 107, "small": 56}
#: the patch: cortex within this path length of the centre (mm)
PATCH_MM = 5.0
#: results within this distance of a box face are not used (mm)
FACE_MM = 2.0
#: "a voxel" as a length (mm)
H = 0.16
#: a label-0 piece smaller than this, not touching a box face, is tissue
SPECK_VOXELS = 64

HEMI = "R"
CORTEX = CORTEX_LABEL[HEMI]
WM_LABELS = FILLED_LABELS[HEMI]


def box_bounds(half: int, centre: tuple[int, int, int],
               shape: tuple[int, int, int] = GRID_SHAPE) -> tuple[list[int], list[int]]:
    """[lo, hi) of the box centre +- half, cut at the grid's ends."""
    c = np.asarray(centre)
    lo = np.maximum(c - half, 0)
    hi = np.minimum(c + half + 1, shape)
    return lo.tolist(), hi.tolist()


# ------------------------------------------------------------------ a box

@dataclass
class PatchBox:
    """A crop set read back, with the labels as the plan uses them."""

    root: Path
    crop: C.Crop
    lo: np.ndarray            # the box's lo in grid voxels
    centre_grid: tuple[int, int, int]  # the patch's centre in grid voxels (patch_crop.py --centre)
    affine: np.ndarray        # box voxel -> scanner mm
    vox: np.ndarray           # voxel size per axis (mm)
    dseg: np.ndarray
    echoes: np.ndarray        # (3, *shape) float32
    tissue: np.ndarray        # every label but 0, with the specks
    cortex: np.ndarray
    wm: np.ndarray
    specks: dict[str, int] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int, int]:
        s = self.dseg.shape
        return (int(s[0]), int(s[1]), int(s[2]))

    @property
    def centre(self) -> np.ndarray:
        """The centre voxel on the box's grid."""
        return np.asarray(self.centre_grid) - self.lo

    def to_mm(self, ijk: np.ndarray) -> np.ndarray:
        """Box voxel coordinates (..., 3) to scanner mm."""
        p = np.asarray(ijk, np.float64)
        return p @ self.affine[:3, :3].T + self.affine[:3, 3]

    def to_vox(self, xyz: np.ndarray) -> np.ndarray:
        """Scanner mm (..., 3) to box voxel coordinates."""
        A = np.linalg.inv(self.affine)
        p = np.asarray(xyz, np.float64)
        return p @ A[:3, :3].T + A[:3, 3]

    def save(self, path: Path, data: np.ndarray, dtype: Any = np.float32) -> Path:
        """A volume on the box's grid with the box's affine."""
        return save_nifti(path, data, self.affine, dtype)

    def face_ok(self, mm: float = FACE_MM) -> np.ndarray:
        """The voxels at least mm from every face of the box."""
        return face_mask(self.shape, self.vox, mm)


def crop_sidecar(root: Path) -> Path:
    """The crop/1 sidecar of the crop set in root."""
    found = sorted(Path(root).rglob(f"*_desc-{C.CROP_DESC}_{C.CROP_SUFFIX}.json"))
    if len(found) != 1:
        raise FileNotFoundError(f"{root}: {len(found)} crop sidecars, need one")
    return found[0]


def crop_centre(root: Path) -> tuple[int, int, int]:
    """The patch's centre in grid voxels, from patch_crop.py's run.json in root."""
    i, j, k = json.loads((Path(root) / "run.json").read_text())["Settings"]["Centre"]
    return int(i), int(j), int(k)


def tissue_with_specks(dseg: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """Tissue is every label but 0, and each 6-connected piece of label 0 of
    fewer than SPECK_VOXELS voxels that does not touch a box face."""
    out = dseg == OUTSIDE
    lab, n = ndi.label(out)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    face = np.zeros(n + 1, bool)
    for ax in range(3):
        for s in (0, -1):
            face[np.unique(np.take(lab, s, axis=ax))] = True
    small = (sizes < SPECK_VOXELS) & ~face
    small[0] = False
    speck = small[lab]
    tissue = ~out | speck
    return tissue, {"SpeckPieces": int(small.sum()), "SpeckVoxels": int(speck.sum())}


def load_box(root: Path, verify: bool = False, centre: tuple[int, int, int] | None = None) -> PatchBox:
    """The crop set written by patch_crop.py in root (centre: only for
    patch_crop.py itself, whose run.json is not written yet)."""
    c = C.load_crop(crop_sidecar(root), verify=verify)
    dseg = np.asarray(c.dseg)
    tissue, specks = tissue_with_specks(dseg)
    return PatchBox(
        root=Path(root),
        crop=c,
        lo=np.asarray(c.box.lo),
        centre_grid=centre or crop_centre(root),
        affine=c.affine,
        vox=C.voxel_size(c.affine),
        dseg=dseg,
        echoes=c.echo_stack(),
        tissue=tissue,
        cortex=dseg == CORTEX,
        wm=np.isin(dseg, WM_LABELS),
        specks=specks,
    )


def save_nifti(path: Path, data: np.ndarray, affine: np.ndarray, dtype: Any = np.float32) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(np.asarray(data, dtype), affine)
    img.set_qform(affine, code=1)
    img.set_sform(affine, code=1)
    nib.save(img, path)
    return path


def load_nifti(path: Path, dtype: Any = np.float32) -> np.ndarray:
    return np.asarray(nib.load(path).dataobj, dtype)


def face_mask(shape: tuple[int, ...], vox: np.ndarray, mm: float = FACE_MM) -> np.ndarray:
    """The voxels whose centres are at least mm from every face of the box
    (a face is half a voxel beyond the first and last centres)."""
    ok = np.ones(shape, bool)
    for ax in range(3):
        n = shape[ax]
        x = (np.arange(n) + 0.5) * vox[ax]
        good = (x >= mm) & ((n * vox[ax] - x) >= mm)
        sh = [1, 1, 1]
        sh[ax] = n
        ok &= good.reshape(sh)
    return ok


def patch_mask(box: PatchBox, root: Path | None = None) -> np.ndarray:
    """The patch mask that patch_crop.py wrote next to the crop (bool)."""
    return load_nifti(Path(root or box.root) / "patch.nii.gz", np.uint8) > 0


# ------------------------------------------------------------------ run record

class Run:
    """run.json of a run: its arguments, settings, time, peak memory and the
    counts that the plan asks for. Write with done()."""

    def __init__(self, out: Path, settings: dict[str, Any] | None = None) -> None:
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()
        self.rec: dict[str, Any] = {
            "Script": Path(sys.argv[0]).name,
            "Arguments": sys.argv[1:],
            "Started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "Settings": dict(settings or {}),
            "Counts": {},
            "Notes": [],
        }

    def count(self, **kw: Any) -> None:
        self.rec["Counts"].update(kw)

    def setting(self, **kw: Any) -> None:
        self.rec["Settings"].update(kw)

    def note(self, s: str) -> None:
        print(s, flush=True)
        self.rec["Notes"].append(s)

    def done(self, name: str = "run.json") -> Path:
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak = r if sys.platform == "darwin" else r * 1024
        self.rec["Seconds"] = round(time.time() - self.t0, 2)
        self.rec["PeakMemoryGB"] = round(peak / 2**30, 3)
        p = self.out / name
        p.write_text(json.dumps(self.rec, indent=1, default=_json))
        return p


def _json(x: Any) -> Any:
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x))


# ------------------------------------------------------------------ sampling

def sample(vol: np.ndarray, ijk: np.ndarray, order: int = 1, cval: float = np.nan) -> np.ndarray:
    """vol at box voxel coordinates ijk (..., 3), trilinear by default; cval
    beyond the grid."""
    p = np.asarray(ijk, np.float64)
    flat = p.reshape(-1, 3).T
    out = ndi.map_coordinates(np.asarray(vol, np.float64), flat, order=order, mode="constant", cval=cval)
    return out.reshape(p.shape[:-1])


def nearest(vol: np.ndarray, ijk: np.ndarray) -> np.ndarray:
    """vol at the nearest voxel of ijk (..., 3); clipped to the grid."""
    p = np.rint(np.asarray(ijk)).astype(np.int64)
    for a in range(3):
        p[..., a] = np.clip(p[..., a], 0, vol.shape[a] - 1)
    return vol[p[..., 0], p[..., 1], p[..., 2]]


# ------------------------------------------------------------------ the three-point derivative

def lagrange_d0(x: np.ndarray) -> np.ndarray:
    """The weights at x (..., 3) of the derivative at 0 of the quadratic
    through the three nodes x."""
    x = np.asarray(x, np.float64)
    w = np.empty_like(x)
    for j in range(3):
        a, b = [m for m in range(3) if m != j]
        w[..., j] = (-x[..., a] - x[..., b]) / ((x[..., j] - x[..., a]) * (x[..., j] - x[..., b]))
    return w


@dataclass
class Derivative:
    """The derivative along one axis at every voxel of a domain, as weights:
    d f / d x_axis = wm f(-1) + w0 f(0) + wp f(+1) + wc f_surface, where f(-1),
    f(+1) are the neighbours along the axis and f_surface the value on the
    surface (0 for tau). Weights of a neighbour that is not used are 0."""

    wm: np.ndarray
    w0: np.ndarray
    wp: np.ndarray
    wc: np.ndarray
    kind: np.ndarray  # 0 central, 1 three-point one crossing, 2 two crossings, 3 one-sided, 4 none

    def apply(self, f: np.ndarray, axis: int, surface_value: float = 0.0) -> np.ndarray:
        fm = shift(f, axis, -1)
        fp = shift(f, axis, +1)
        fm = np.where(self.wm != 0, fm, 0.0)
        fp = np.where(self.wp != 0, fp, 0.0)
        return self.wm * fm + self.w0 * f + self.wp * fp + self.wc * surface_value


def shift(a: np.ndarray, axis: int, d: int, fill: float = np.nan) -> np.ndarray:
    """b[x] = a[x + d e_axis] (fill beyond the grid)."""
    out = np.full(a.shape, fill, dtype=np.float64)
    src = [slice(None)] * a.ndim
    dst = [slice(None)] * a.ndim
    if d > 0:
        src[axis], dst[axis] = slice(d, None), slice(None, -d)
    else:
        src[axis], dst[axis] = slice(None, d), slice(-d, None)
    out[tuple(dst)] = a[tuple(src)]
    return out


def crossing_theta(phi: np.ndarray, axis: int, d: int) -> np.ndarray:
    """θ: the fraction of the edge from each voxel to its neighbour at d along
    axis where phi (linear on the edge) is 0. NaN where the neighbour is not
    on the other side (phi > 0 at the voxel, <= 0 at the neighbour) or beyond
    the grid."""
    pn = shift(phi, axis, d)
    p = phi.astype(np.float64)
    ok = (p > 0) & (pn <= 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        th = p / (p - pn)
    return np.where(ok, th, np.nan)


def three_point(phi: np.ndarray, domain: np.ndarray, axis: int, h: float) -> Derivative:
    """The plan's three-point derivative along axis at the voxels of domain
    (inside the surface phi > 0). An outside neighbour (phi <= 0) is replaced
    by the surface crossing at θ h, where f = f_surface:
    - both neighbours in the domain: central difference;
    - one outside, the other in the domain: the quadratic through the
      crossing, the voxel and the inner neighbour;
    - both outside: the quadratic through the two crossings and the voxel;
    - one outside, the other neither outside nor in the domain (the domain's
      far edge or the grid's end): the two-point difference to the crossing;
    - one in the domain, the other neither: the one-sided difference;
    - otherwise no derivative (kind 4, all weights 0).
    """
    s = phi.shape
    inside = phi > 0
    dom = domain & inside
    nb_dom = {d: shift(dom.astype(float), axis, d, 0.0) > 0 for d in (-1, 1)}
    th = {d: crossing_theta(phi, axis, d) for d in (-1, 1)}
    out = {d: np.isfinite(th[d]) for d in (-1, 1)}
    wm, w0, wp, wc = (np.zeros(s) for _ in range(4))
    kind = np.full(s, 4, np.int8)

    m = dom & nb_dom[-1] & nb_dom[1]
    wm[m], wp[m], kind[m] = -0.5 / h, 0.5 / h, 0

    # crossing on +, inner neighbour on -
    m = dom & out[1] & nb_dom[-1]
    x = np.stack([np.full(m.sum(), -h), np.zeros(m.sum()), th[1][m] * h], -1)
    w = lagrange_d0(x)
    wm[m], w0[m], wc[m], kind[m] = w[:, 0], w[:, 1], w[:, 2], 1
    # crossing on -, inner neighbour on +
    m = dom & out[-1] & nb_dom[1]
    x = np.stack([-th[-1][m] * h, np.zeros(m.sum()), np.full(m.sum(), h)], -1)
    w = lagrange_d0(x)
    wc[m], w0[m], wp[m], kind[m] = w[:, 0], w[:, 1], w[:, 2], 1
    # crossings on both sides
    m = dom & out[-1] & out[1]
    x = np.stack([-th[-1][m] * h, np.zeros(m.sum()), th[1][m] * h], -1)
    w = lagrange_d0(x)
    wc[m], w0[m], kind[m] = w[:, 0] + w[:, 2], w[:, 1], 2
    # crossing on one side, nothing on the other
    for d in (-1, 1):
        m = dom & out[d] & ~nb_dom[-d] & ~out[-d]
        t = th[d][m] * h
        # (f_s - f0) / (d t)
        w0[m], wc[m], kind[m] = -1.0 / (d * t), 1.0 / (d * t), 3
    # one-sided in the domain
    m = dom & nb_dom[1] & ~nb_dom[-1] & ~out[-1]
    w0[m], wp[m], kind[m] = -1.0 / h, 1.0 / h, 3
    m = dom & nb_dom[-1] & ~nb_dom[1] & ~out[1]
    w0[m], wm[m], kind[m] = 1.0 / h, -1.0 / h, 3
    return Derivative(wm, w0, wp, wc, kind)


def gradient(f: np.ndarray, phi: np.ndarray, domain: np.ndarray, vox: np.ndarray,
             surface_value: float = 0.0) -> np.ndarray:
    """∇f (..., 3) at the domain's voxels by the three-point derivative; NaN
    where an axis has none."""
    g = np.full(f.shape + (3,), np.nan)
    ff = np.where(domain, f, np.nan).astype(np.float64)
    for ax in range(3):
        D = three_point(phi, domain, ax, float(vox[ax]))
        v = D.apply(ff, ax, surface_value)
        g[..., ax] = np.where(D.kind < 4, v, np.nan)
    return g


# ------------------------------------------------------------------ fields of the code checks

def grid_points(shape: tuple[int, ...], vox: np.ndarray) -> np.ndarray:
    """Voxel centres in mm from voxel (0, 0, 0), (*shape, 3)."""
    ii = np.indices(shape, dtype=np.float64)
    return np.stack([ii[a] * vox[a] for a in range(3)], -1)


def plane_field(shape: tuple[int, ...], vox: np.ndarray, normal: np.ndarray, point_mm: np.ndarray) -> np.ndarray:
    """φ of a plane through point_mm (box mm from voxel 0) with tissue on the
    side of normal: φ = n · (x − p), the signed distance in mm, float32."""
    n = np.asarray(normal, np.float64)
    n = n / np.linalg.norm(n)
    return ((grid_points(shape, vox) - np.asarray(point_mm)) @ n).astype(np.float32)


def sphere_field(shape: tuple[int, ...], vox: np.ndarray, centre_mm: np.ndarray, radius: float,
                 tissue_inside: bool = True) -> np.ndarray:
    """φ of a sphere: R − |x − c| (tissue inside) or |x − c| − R, in mm."""
    r = np.linalg.norm(grid_points(shape, vox) - np.asarray(centre_mm), axis=-1)
    return (radius - r if tissue_inside else r - radius).astype(np.float32)
