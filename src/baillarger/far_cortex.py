"""Cortex far from the WM: a check of the input labels before the WM steps.

Where pathology takes away the contrast between the WM and the cortex, a
segmentation can give the cortex label to whole gyri, with no WM label in
them. The cortex label is then far from any WM label. A fused sulcus is not:
each bank has the WM behind it. This command finds the cortex label that is
more than FAR_MM from the WM labels, grows each such place back into the
cortex label by the same distance, so that a region shows the whole patch
with no WM core, and lists the regions, largest first. A person looks at them
in that order and corrects the labels in the editor. The list orders the
review; it does not judge a region.

The command line:

    python -m baillarger.far_cortex LABELS --out DERIVATIVES [--edits EDITS] \\
        [--far-mm MM]

LABELS is the input labels of baillarger.white_dseg (for example the excised
aseg, baillarger.excisions). EDITS is the diff of the label edits
(docs/formats/label-edits.md), applied first. The command writes the regions
(desc-farcortex_dseg) with their table and sidecar
(docs/formats/far-cortex.md).

The distances are exact Euclidean distances, in mm: the separable transform
of Felzenszwalb and Huttenlocher (2012), one axis at a time, on the bounding
box of the cortex and WM labels, in float32 (sq_distance). Memory: about 30
bytes a voxel of the grid at the peak (9.3 GB for a hemisphere at 0.16 mm).
At 50 um this needs blocks.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import numpy.typing as npt
from scipy import ndimage as ndi

from baillarger import label_edits
from baillarger._jit import njit, prange
from baillarger.bids import (
    COMMON_KEYS,
    Key,
    SidecarSpec,
    dataset_description,
    derivative_path,
    entities,
    provenance,
    sidecar_path,
    sources,
    write_sidecar,
)
from baillarger.labels import CORTEX_LABEL, FILLED_LABELS
from baillarger.timing import Laps, log, log_to_stderr
from baillarger.white_dseg import hemisphere

type Bool = npt.NDArray[np.bool_]
type F32 = npt.NDArray[np.float32]
type U16 = npt.NDArray[np.uint16]

#: mm: a cortex voxel farther than this from the WM labels is far. A bank of
#: cortex is about 2 to 3 mm thick, so a fused sulcus stays below it
FAR_MM = 3.5

#: the table's columns (docs/formats/far-cortex.md)
COLUMNS = ("index", "name", "voxels", "volume_mm3", "far_mm", "i", "j", "k")

#: docs/formats/far-cortex.md
FAR_SPEC = SidecarSpec(
    "far-cortex/1",
    COMMON_KEYS
    + (
        Key("Hemisphere", "string", True, "R or L"),
        Key("CortexLabel", "integer", True, "the cortex label"),
        Key("WMLabels", "array of integers", True, "the labels taken as the WM"),
        Key("FarMM", "number", True, "the distance from the WM that is far"),
        Key("CortexVoxels", "integer", True, "voxels with the cortex label"),
        Key("FarVoxels", "integer", True, "cortex voxels farther than FarMM"),
        Key("Regions", "integer", True, "rows of the table"),
        Key("RegionVoxels", "integer", True, "voxels of all the regions"),
    ),
)


@dataclass
class Regions:
    """The regions of one segmentation: dseg holds each region's index (1 is
    the largest) at its voxels and 0 elsewhere; rows are the table's rows, in
    index order; far is the number of far voxels."""

    dseg: U16
    rows: list[dict[str, Any]]
    far: int


def _box(m: Bool) -> tuple[slice, ...]:
    """The bounding box of m's True voxels (the whole grid if none)."""
    if not m.any():
        return tuple(slice(0, n) for n in m.shape)
    out = []
    for ax in range(m.ndim):
        hit = np.flatnonzero(m.any(axis=tuple(a for a in range(m.ndim) if a != ax)))
        out.append(slice(int(hit[0]), int(hit[-1]) + 1))
    return tuple(out)


@njit(cache=True, parallel=True)
def _lines(g: F32, s: float) -> None:
    """In place, along the last axis of g (squared distances, mm^2, +inf
    where none yet): the squared distance to the nearest point of the lower
    envelope of the parabolas (x - p s)^2 + g[p], for each line of g
    (Felzenszwalb and Huttenlocher 2012, with the voxel spacing s, mm)."""
    n0, n1, n = g.shape
    for ij in prange(n0 * n1):
        i, j = ij // n1, ij % n1
        f = g[i, j].astype(np.float64)
        v = np.empty(n, np.int64)
        z = np.empty(n + 1, np.float64)
        k = -1
        for p in range(n):
            if f[p] == np.inf:
                continue
            xp = p * s
            sint = -np.inf
            while k >= 0:
                xv = v[k] * s
                sint = ((f[p] + xp * xp) - (f[v[k]] + xv * xv)) / (2.0 * (xp - xv))
                if sint <= z[k]:
                    k -= 1
                else:
                    break
            if k < 0:
                k = 0
                v[0] = p
                z[0] = -np.inf
            else:
                k += 1
                v[k] = p
                z[k] = sint
            z[k + 1] = np.inf
        if k < 0:
            continue  # no point on this line: all stay +inf
        m = 0
        for q in range(n):
            xq = q * s
            while z[m + 1] < xq:
                m += 1
            dx = xq - v[m] * s
            g[i, j, q] = np.float32(dx * dx + f[v[m]])


def sq_distance(sites: Bool, vox: tuple[float, float, float]) -> F32:
    """The squared Euclidean distance (mm^2, float32) from each voxel's centre
    to the nearest centre of a True voxel of sites, with the voxel size vox
    (mm); +inf everywhere if sites has none."""
    g = np.where(sites, np.float32(0), np.float32(np.inf))
    for ax in (2, 1, 0):
        _lines(np.moveaxis(g, ax, -1), float(vox[ax]))
    return g


def wm_distance(cortex: Bool, wm: Bool, vox: tuple[float, float, float]) -> F32:
    """The distance (mm) from each cortex voxel to the nearest WM voxel; 0
    elsewhere, +inf at each cortex voxel if there is no WM."""
    out = np.zeros(cortex.shape, np.float32)
    if not cortex.any():
        return out
    if not wm.any():
        out[cortex] = np.inf
        return out
    b = _box(cortex | wm)
    g = sq_distance(wm[b], vox)
    np.sqrt(g, out=g)
    g[~cortex[b]] = 0
    out[b] = g
    return out


def far_regions(
    labels: npt.ArrayLike,
    hemi: str,
    vox: tuple[float, float, float],
    far_mm: float = FAR_MM,
) -> Regions:
    """The regions of cortex far from the WM in labels (docs/formats/far-
    cortex.md, The regions): the far voxels are the cortex voxels more than
    far_mm from the WM labels (FILLED_LABELS); a region is a 26-connected
    piece of the cortex voxels within far_mm of a far voxel. Raises ValueError
    if far_mm is not above 0."""
    if not far_mm > 0:
        raise ValueError(f"the far distance must be above 0 mm, not {far_mm}")
    a = np.asarray(labels)
    cortex = a == CORTEX_LABEL[hemi]
    d = wm_distance(cortex, np.isin(a, FILLED_LABELS[hemi]), vox)
    far = d > far_mm
    n_far = int(far.sum())
    grown = np.zeros(a.shape, bool)
    if far.any():
        # the grown region is within far_mm of a far voxel: a box with that
        # margin round the far voxels holds it
        pad = [int(np.ceil(far_mm / v)) + 1 for v in vox]
        b = tuple(
            slice(max(s.start - p, 0), min(s.stop + p, n))
            for s, p, n in zip(_box(far), pad, a.shape, strict=True)
        )
        near = sq_distance(far[b], vox) <= np.float32(far_mm * far_mm)
        grown[b] = near & cortex[b]
        del near
    del far
    # the regions, in the box of the grown voxels
    gb = _box(grown)
    lab, n = ndi.label(grown[gb], np.ones((3, 3, 3), bool))
    del grown
    db = d[gb]
    ids = np.arange(1, n + 1)
    size = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    top = ndi.maximum(db, lab, ids) if n else np.zeros(0)
    # each region's deepest voxel: the first (C order) with its largest distance
    peak = np.zeros(n + 1, np.float32)
    peak[1:] = top
    deep = np.flatnonzero((lab > 0) & (db == peak[lab]))
    _, first = np.unique(lab.reshape(-1)[deep], return_index=True)
    lo = np.array([s.start for s in gb])
    at = [
        tuple(int(v) for v in np.unravel_index(f, lab.shape) + lo) for f in deep[first]
    ]
    flat = [int(np.ravel_multi_index(x, a.shape)) for x in at]
    # largest first; ties: the deepest voxel's index
    order = sorted(range(n), key=lambda i: (-int(size[i]), flat[i]))
    new = np.zeros(n + 1, np.uint16)
    rows = []
    mm3 = float(np.prod(vox))
    for rank, i in enumerate(order, 1):
        new[i + 1] = rank
        ijk = [int(x) for x in at[i]]
        rows.append(
            dict(
                index=rank,
                name=f"far-{rank}",
                voxels=int(size[i]),
                volume_mm3=round(int(size[i]) * mm3, 3),
                far_mm=round(float(top[i]), 3),
                i=ijk[0],
                j=ijk[1],
                k=ijk[2],
            )
        )
    dseg = np.zeros(a.shape, np.uint16)
    dseg[gb] = new[lab]
    return Regions(dseg, rows, n_far)


def _write_table(path: Path, rows: list[dict[str, Any]]) -> None:
    lines = ["\t".join(COLUMNS)]
    lines += ["\t".join(str(r[c]) for c in COLUMNS) for r in rows]
    path.write_text("\n".join(lines) + "\n")


def read_table(path: Path) -> list[dict[str, Any]]:
    """The rows of a table written by write_far_cortex."""
    head, *lines = path.read_text().splitlines()
    if tuple(head.split("\t")) != COLUMNS:
        raise ValueError(f"{path.name}: the columns are not {COLUMNS}")
    rows = []
    for line in lines:
        v = dict(zip(COLUMNS, line.split("\t"), strict=True))
        rows.append(
            {
                c: v[c] if c == "name" else float(v[c]) if "mm" in c else int(v[c])
                for c in COLUMNS
            }
        )
    return rows


def write_far_cortex(
    labels: Path, out: Path, edits: Path | None = None, far_mm: float = FAR_MM
) -> dict[str, Path]:
    """The command: the regions of cortex far from the WM in the labels at
    labels, with the label edits at edits applied first if given, written to
    the BIDS derivatives root out (docs/formats/far-cortex.md). Raises
    ValueError for a diff on another grid or hemisphere. Returns the paths
    written, by role."""
    lap = Laps()
    img = nib.load(labels)
    if not isinstance(img, nib.nifti1.Nifti1Image):
        raise ValueError(f"{labels.name}: not a NIfTI-1 image")
    vox = tuple(float(z) for z in img.header.get_zooms()[:3])
    a = np.asarray(img.dataobj)
    hemi = hemisphere(a)
    if edits is not None:
        e = label_edits.read(edits, shape=a.shape, affine=img.affine, hemisphere=hemi)
        a = label_edits.apply(a, e)
    lap("read")
    r = far_regions(a, hemi, (vox[0], vox[1], vox[2]), far_mm)
    lap("regions")
    log.info(f"far_cortex: {len(r.rows)} regions, {r.far} far voxels")
    ents = entities(labels)
    dataset_description(out)
    p = dict(
        dseg=derivative_path(out, ents, "dseg", ".nii.gz", hemi=hemi, desc="farcortex")
    )
    p["table"] = p["dseg"].with_name(p["dseg"].name.replace(".nii.gz", ".tsv"))
    p["dseg"].parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.nifti1.Nifti1Image(r.dseg, img.affine), p["dseg"])
    _write_table(p["table"], r.rows)
    cortex = int((a == CORTEX_LABEL[hemi]).sum())
    write_sidecar(
        sidecar_path(p["dseg"]),
        FAR_SPEC,
        dict(
            SpecVersion=FAR_SPEC.version,
            Description="The regions of the cortex label far from the WM "
            "labels: each voxel holds its region's index (1 is the largest), "
            "0 elsewhere.",
            **sources(labels, *([] if edits is None else [edits])),
            Provenance=provenance("baillarger.far_cortex.write_far_cortex"),
            Hemisphere=hemi,
            CortexLabel=CORTEX_LABEL[hemi],
            WMLabels=list(FILLED_LABELS[hemi]),
            FarMM=far_mm,
            CortexVoxels=cortex,
            FarVoxels=r.far,
            Regions=len(r.rows),
            RegionVoxels=int(sum(x["voxels"] for x in r.rows)),
        ),
    )
    lap("write")
    return p


def main(argv: list[str] | None = None) -> None:
    log_to_stderr()
    ap = argparse.ArgumentParser(description="the cortex label far from the WM")
    ap.add_argument("labels", type=Path, help="a BIDS-named segmentation (NIfTI)")
    ap.add_argument(
        "--edits", type=Path, help="the label edits (a .tsv diff, label-edits/1)"
    )
    ap.add_argument(
        "--far-mm",
        type=float,
        default=FAR_MM,
        help=f"the distance from the WM that is far (default {FAR_MM} mm)",
    )
    ap.add_argument("--out", required=True, type=Path, help="BIDS derivatives root")
    a = ap.parse_args(argv)
    for role, path in write_far_cortex(a.labels, a.out, a.edits, a.far_mm).items():
        print(f"{role}: {path}")


if __name__ == "__main__":
    main()
