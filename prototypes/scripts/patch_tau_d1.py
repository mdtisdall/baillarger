"""Work item 3 of docs/plans/patch-outside-in.md, candidate D1: the arrival
time under the data's metric, one pass of anisotropic fast marching from the
surface (fronts.march with a start time per seed voxel).

    patch_tau_d1.py BOX_DIR SURFACE_DIR NOISE OUT_ROOT FIG_DIR
        [--orient-dilate-mm D | --orient-omega] [--ratios 1,3]

Options: the data normal's mask (patch_tau_lib.data_normal; the cache and the
candidates' suffix from patch_tau_lib.orient_variant, as in patch_tau_d2.py):
--orient-dilate-mm D, the cortex label dilated by D (default 0.48);
--orient-omega, the tissue of Ω (no label). --ratios: the r values to run
(default 1,3). A variant's candidates are D1-r3-w12 and so on, its figure
FIG_DIR/D1<suffix>-<box>.png.

- n̂, c: patch_tau_lib.data_normal(box, NOISE), cached in
  item-3/<box>/orient.npz = OUT_ROOT/../../<box>/orient.npz (OUT_ROOT is
  item-3/<SURF>/<box>). Read if it exists; written atomically (temp name,
  then rename) if this run computes it.
- The metric: riemann_from_direction(n̂, 1 + (r − 1) c); identity where orient
  gives no value (n̂ = 0). Two runs: r = 1 and r = 3.
- The domain (march's mask) is Ω (patch_tau_lib.omega). The sources: the
  voxels of Ω with a 6-neighbour outside the surface (φ <= 0), one label,
  each with its D0 (distance to the mesh, mm) as seed_time.
- spacing = the box's voxel size. The metric is in the box's array axes in
  mm: orient's gradients are central differences along each array axis
  divided by that axis's voxel size, so n̂ is a unit vector in (array axis,
  mm) coordinates, the frame in which march reads a metric with spacing =
  the voxel size. No affine is applied to n̂; the affine's sign flips map
  array axes to scanner axes only for display (checked diagonal here).
- τ = −arrival on Ω, NaN where unreached and outside Ω.

Writes OUT_ROOT/D1-r1/{tau.nii.gz,run.json}, OUT_ROOT/D1-r3/{...}, and the
level figure FIG_DIR/D1-<box>.png. run.json "CodeChecks": D1 at ratio 1 on a
plane surface, straight and oblique (normal ∝ (1, 2, 0.5)), in a synthetic
box, against the exact distance, away from the box faces.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import patch_lib as PL
import patch_tau_lib as TL
from scipy import ndimage as ndi

from baillarger.fronts.march import march, riemann_from_direction

RATIOS = (1.0, 3.0)
PCT = (50, 90, 99, 99.9, 100)
#: the synthetic box of the code checks (voxels per axis)
CHECK_SHAPE = (96, 96, 96)
SIX = [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]


def pct(x: np.ndarray) -> dict[str, Any]:
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"N": 0}
    out: dict[str, Any] = {"N": int(x.size)}
    for p in PCT:
        out[f"P{p:g}"] = float(np.percentile(x, p))
    out["Mean"] = float(x.mean())
    return out


def sources(phi: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The voxels of mask with a 6-neighbour outside the surface (φ <= 0)
    on the grid (a neighbour beyond the grid does not count)."""
    out = phi <= 0
    near = np.zeros(phi.shape, bool)
    for d in SIX:
        for a in range(3):
            if d[a] == 0:
                continue
            near |= PL.shift(out.astype(float), a, d[a], 0.0) > 0
    return mask & near


def run_d1(
    om: TL.Omega, phi: np.ndarray, metric: np.ndarray, vox: np.ndarray
) -> tuple[np.ndarray, dict[str, Any]]:
    """Arrival on the grid (inf where unreached / outside Ω) and counts."""
    src = sources(phi, om.mask)
    lab = np.where(src, 0, -1).astype(np.int64)
    st = om.to_grid(om.d0, fill=np.nan)
    t0 = time.time()
    fr = march(metric, lab, mask=om.mask, spacing=vox, seed_time=st)
    secs = time.time() - t0
    arr = fr.arrival
    reached = om.mask & np.isfinite(arr)
    early = src & (arr < st - 1e-12)
    return arr, {
        "OmegaVoxels": int(om.mask.sum()),
        "SourceVoxels": int(src.sum()),
        "ReachedVoxels": int(reached.sum()),
        "UnreachedOmegaVoxels": int((om.mask & ~reached).sum()),
        "SourcesReachedBeforeTheirStartTime": int(early.sum()),
        "MarchSeconds": round(secs, 2),
    }


# ------------------------------------------------------------------ code checks


def code_checks(vox: np.ndarray) -> dict[str, Any]:
    """D1 at ratio 1 (identity metric) on plane surfaces in a synthetic box
    against the exact distance φ; error over the voxels of Ω at least FACE_MM
    from every face whose foot point is also at least FACE_MM inside."""
    shape = CHECK_SHAPE
    size = np.asarray(shape) * vox
    centre = (np.asarray(shape) - 1) / 2 * vox
    res: dict[str, Any] = {
        "Shape": list(shape),
        "VoxelMM": vox.tolist(),
        "Metric": "identity (ratio 1)",
    }
    for name, nrm in (("Straight", (1.0, 0.0, 0.0)), ("Oblique", (1.0, 2.0, 0.5))):
        n = np.asarray(nrm) / np.linalg.norm(nrm)
        # the plane 2.5 mm before the centre on the tissue side's opposite: Ω (5 mm) fits
        p = centre - 2.5 * n
        phi = PL.plane_field(shape, vox, n, p)
        surf = TL.synthetic_surface(phi, vox)
        om = TL.omega(surf, vox)
        arr, counts = run_d1(om, phi, np.eye(3), vox)
        X = PL.grid_points(shape, vox)
        foot = X - phi[..., None].astype(np.float64) * n
        okf = np.all(
            (foot >= PL.FACE_MM - 0.5 * vox) & (foot <= size - 0.5 * vox - PL.FACE_MM),
            axis=-1,
        )
        sel = om.mask & PL.face_mask(shape, vox) & okf & np.isfinite(arr)
        err = arr[sel] - phi[sel]
        d0err = om.to_grid(om.d0)[sel] - phi[sel]
        res[name] = {
            "Normal": n.tolist(),
            "Counts": counts,
            "AbsErrorD1MinusDistanceMM": pct(np.abs(err)),
            "SignedErrorD1MinusDistanceMM": pct(err),
            "AbsErrorD0MinusDistanceMM": pct(np.abs(d0err)),
        }
        print(
            f"code check {name}: |D1 − d| {res[name]['AbsErrorD1MinusDistanceMM']}",
            flush=True,
        )
    return res


# ------------------------------------------------------------------ the data normal, cached atomically


def data_normal_cached(
    box: PL.PatchBox,
    noise: Path,
    cache: Path,
    dilate_mm: float = TL.DILATE_MM,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    if cache.exists():
        n, c = TL.data_normal(box, noise, cache=cache)
        return n, c, "read"
    n, c = TL.data_normal(box, noise, cache=None, dilate_mm=dilate_mm, mask=mask)
    if mask is None:
        dc = ndi.distance_transform_edt(~box.cortex, sampling=box.vox)
        ctx = dc <= dilate_mm + 1e-6
    else:
        ctx = mask
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(f"{cache.stem}.tmp-{os.getpid()}.npz")
    np.savez(tmp, n=n, c=c, mask=ctx)
    if cache.exists():  # another run wrote it meanwhile; keep theirs
        tmp.unlink()
        n, c = TL.data_normal(box, noise, cache=cache)
        return n, c, "read (written by another run meanwhile)"
    os.replace(tmp, cache)
    return n, c, "computed and written"


# ------------------------------------------------------------------ main


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("box_dir", "surface_dir", "noise", "out_root", "fig_dir"):
        ap.add_argument(a, type=Path)
    ap.add_argument("--orient-dilate-mm", type=float, default=TL.DILATE_MM)
    ap.add_argument("--orient-omega", action="store_true")
    ap.add_argument("--ratios", default=",".join(f"{r:g}" for r in RATIOS))
    args = ap.parse_args()
    box_dir, surf_dir, noise, out_root, fig_dir = (
        args.box_dir, args.surface_dir, args.noise, args.out_root, args.fig_dir)
    ratios = tuple(float(x) for x in args.ratios.split(","))
    suffix, cache_name = TL.orient_variant(args.orient_dilate_mm, args.orient_omega)
    box_name = out_root.name
    if box_name != box_dir.name:
        raise SystemExit(
            f"OUT_ROOT's box {box_name!r} is not BOX_DIR's {box_dir.name!r}"
        )
    cache = (out_root / cache_name if args.orient_omega
             else out_root.parent.parent / box_name / cache_name)

    t_all = time.time()
    box = PL.load_box(box_dir)
    vox = np.asarray(box.vox, np.float64)
    A = box.affine[:3, :3]
    off = A - np.diag(np.diag(A))
    affine_note = {
        "Diagonal": [float(v) for v in np.diag(A)],
        "MaxOffDiagonal": float(np.abs(off).max()),
        "IsDiagonal": bool(np.abs(off).max() <= 1e-6 * np.abs(np.diag(A)).max()),
        "ArrayAxisToScanner": [
            f"array axis {a} -> scanner axis {int(np.argmax(np.abs(A[:, a])))} sign {int(np.sign(A[np.argmax(np.abs(A[:, a])), a]))}"
            for a in range(3)
        ],
    }
    print("affine", affine_note, flush=True)
    if not affine_note["IsDiagonal"]:
        raise SystemExit(
            "the box's affine is not diagonal; the metric's frame needs a rotation"
        )

    checks = code_checks(vox)

    surf = TL.load_surface(surf_dir, box)
    t0 = time.time()
    om = TL.omega(surf, vox)
    omega_s = time.time() - t0
    print(f"Ω: {om.n} voxels ({omega_s:.1f} s)", flush=True)

    t0 = time.time()
    n_hat, coh, how = data_normal_cached(box, noise, cache, args.orient_dilate_mm,
                                         om.mask if args.orient_omega else None)
    orient_s = time.time() - t0
    has = np.linalg.norm(n_hat, axis=-1) > 0
    orient_counts = {
        "Cache": str(cache),
        "Cache_" + "how": how,
        "Seconds": round(orient_s, 2),
        "OmegaVoxelsWithOrientValue": int((om.mask & has).sum()),
        "OmegaVoxelsWithoutOrientValue": int((om.mask & ~has).sum()),
        "CoherenceInOmegaWithValue": pct(coh[om.mask & has]),
    }
    print("orient", orient_counts, flush=True)

    d0 = om.to_grid(om.d0)
    patch = PL.patch_mask(box) & om.mask
    faces = box.face_ok()
    taus: dict[str, np.ndarray] = {}
    for r in ratios:
        tag = f"D1-r{r:g}{suffix}"
        rec = PL.Run(
            out_root / tag,
            {
                "Ratio": r,
                "Metric": "riemann_from_direction(n, 1 + (r - 1) c); identity where n = 0",
                "SeedTime": "D0 (closest_on distance, mm) at each source voxel",
                "Sources": "voxels of Omega with a 6-neighbour with phi <= 0; one label",
                "Spacing": vox.tolist(),
                "OmegaMM": TL.OMEGA_MM,
                "ClosestOnK": TL.K_FACES,
                "OrientDilateMM": None if args.orient_omega else args.orient_dilate_mm,
                "OrientMask": "tissue of Ω (no label)" if args.orient_omega
                else f"cortex label dilated {args.orient_dilate_mm} mm",
                "FaceMM": PL.FACE_MM,
            },
        )
        rec.rec["Affine"] = affine_note
        rec.rec["Orient"] = orient_counts
        rec.rec["OmegaSeconds"] = round(omega_s, 2)
        t0 = time.time()
        M = riemann_from_direction(n_hat, 1.0 + (r - 1.0) * coh)
        arr, counts = run_d1(om, surf.phi, M, vox)
        del M
        tau = np.where(om.mask & np.isfinite(arr), -arr, np.nan)
        taus[f"D1{suffix} r={r:g}"] = tau
        TL.write_field(out_root / tag, TL.TAU, tau, box)
        rec.count(**counts)
        diff = np.abs(arr - d0)
        sdiff = arr - d0
        rec.rec["AbsD1MinusD0MM"] = {
            "Omega": pct(diff[om.mask]),
            "OmegaAwayFromFaces": pct(diff[om.mask & faces]),
            "Patch": pct(diff[patch]),
        }
        rec.rec["SignedD1MinusD0MM"] = {
            "Omega": pct(sdiff[om.mask]),
            "OmegaAwayFromFaces": pct(sdiff[om.mask & faces]),
            "Patch": pct(sdiff[patch]),
        }
        if r == 1.0:
            rec.note(
                "At r = 1 the metric is the identity everywhere, so |D1 − D0| is D1's own (stencil) "
                "error; AbsD1MinusD0MM.OmegaAwayFromFaces is that error away from the box faces."
            )
        rec.count(
            PatchVoxelsInOmega=int(patch.sum()),
            OmegaVoxelsAwayFromFaces=int((om.mask & faces).sum()),
        )
        rec.rec["CodeChecks"] = checks
        rec.rec["RunSeconds"] = round(time.time() - t0, 2)
        rec.rec["SecondsSinceStart"] = round(time.time() - t_all, 2)
        p = rec.done()
        print(
            f"{tag}: {counts}; |D1−D0| Ω {rec.rec['AbsD1MinusD0MM']['Omega']}; wrote {p}",
            flush=True,
        )

    fig = TL.level_figure(
        box,
        taus,
        surf.phi,
        fig_dir / f"D1{suffix}-{box_name}.png",
        step=0.25,
        title=f"D1{suffix} on {surf_dir.name}, {box_name}: τ level lines every 0.25 (a.u.), surface cyan",
    )
    print(f"figure {fig}; total {time.time() - t_all:.1f} s", flush=True)


if __name__ == "__main__":
    main()
