"""Work item 3 of docs/plans/patch-outside-in.md: D0 and R1 ("Step 2: τ").

    patch_tau_d0.py BOX_DIR SURFACE_DIR OUT_ROOT FIG_DIR

BOX_DIR: a crop set of item 1 (item-1/<box>). SURFACE_DIR: a surface
candidate's directory of item 2 (item-2/<box>/<S>). OUT_ROOT: item-3/<S>/<box>.
FIG_DIR: the progress figures (D0-<box>.png, R1-<box>.png).

Writes
- OUT_ROOT/D0/tau.nii.gz: τ = −D0 on Ω, NaN elsewhere (float32, box grid);
- OUT_ROOT/D0/g_d0.npz: per Ω voxel (in the grid's C order): ijk (box voxel
  indices), lo (the box's lo in grid voxels), g (ĝ_D0, unit, box-voxel axes,
  made unit in mm: the direction in which τ rises), Q (the closest points,
  scanner mm), d0 (mm), face (the closest face);
- OUT_ROOT/R1/fraction.nii.gz: R1 = D0 / (D0 + d_wm), NaN elsewhere;
- run.json in each, D0's with "CodeChecks".

Readings (literal, stated here and in run.json):
- D0's depth is the distance from each Ω voxel centre to the mesh
  (closest_on, k = 24, as patch_tau_lib.omega computes it). k = 24 against
  k = 96 is compared on 20,000 Ω voxels drawn without replacement (numpy
  default_rng(0)); the largest |difference| is reported.
- R1's domain: the cortex label (42) ∩ Ω. Ω already lies inside the surface
  (φ > 0); D0 exists only on Ω, so cortex voxels inside the surface deeper
  than 5 mm from it have no R1. Their count is reported, and so is the count
  of cortex voxels outside the surface (φ ≤ 0), which have no R1 either.
- d_wm: the Euclidean distance (mm, the box's voxel sizes) from the voxel
  centre to the nearest WM voxel centre (patch_lib.WM_LABELS) in the box, less
  half a voxel (h / 2 = 0.08 mm). WM outside the box is not seen.
- Code checks: a 64³ grid with the box's voxel size; mm = voxel × size. Plane
  "straight": normal (1, 0, 0) through the grid's middle; "oblique": normal ∝
  (1, 2, 0.5) through the middle; tissue on the normal's side. The exact
  depth is φ (the plane's signed distance). The voxels compared: Ω voxels
  whose centre is ≥ 2 mm from every face of the grid (a face is half a voxel
  beyond the end centres) and whose foot point on the plane (x − φ n) is also
  ≥ 2 mm from every face. Spheres: radius 3 mm, centre at the grid's middle,
  tissue inside, and tissue outside; exact depth |R − |x − c||; every Ω voxel
  compared (the whole sphere is in the grid). Tolerance 0.02 mm. A failed
  check is recorded as failed; the run goes on.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from scipy import ndimage as ndi

import patch_lib as PL
import patch_tau_lib as TL

#: the k of the comparison
K_COMPARE = 96
#: Ω voxels in the k comparison
K_SAMPLE = 20_000
#: the code checks' grid and tolerance (mm)
CHECK_N = 64
CHECK_TOL = 0.02
SPHERE_R = 3.0
OBLIQUE = (1.0, 2.0, 0.5)
#: R1's fraction levels in the figure
R1_LEVELS = np.arange(0.1, 1.0, 0.1)
PCTS = [0, 1, 5, 25, 50, 75, 95, 99, 100]


def pct(x: np.ndarray) -> dict[str, float]:
    if len(x) == 0:
        return {}
    v = np.percentile(x, PCTS)
    return {f"p{p}": round(float(a), 5) for p, a in zip(PCTS, v)}


# ------------------------------------------------------------------ code checks

def _check(name: str, phi: np.ndarray, vox: np.ndarray, exact_fn, select_fn) -> dict:
    t0 = time.time()
    surf = TL.synthetic_surface(phi, vox)
    om = TL.omega(surf, vox)
    x_mm = om.ijk * vox
    exact = exact_fn(x_mm)
    sel = select_fn(om.ijk, x_mm)
    err = np.abs(om.d0 - exact)[sel]
    mx = float(err.max()) if err.size else float("nan")
    return {
        "Name": name,
        "OmegaVoxels": om.n,
        "ComparedVoxels": int(sel.sum()),
        "MaxError": mx,
        "MeanError": float(err.mean()) if err.size else float("nan"),
        "Tolerance": CHECK_TOL,
        "Passed": bool(err.size > 0 and mx <= CHECK_TOL),
        "Seconds": round(time.time() - t0, 2),
    }


def code_checks(vox: np.ndarray) -> list[dict]:
    shape = (CHECK_N,) * 3
    vox = np.asarray(vox, np.float64)
    mid = (np.array(shape) - 1) / 2.0 * vox
    lo_face = -0.5 * vox
    hi_face = (np.array(shape) - 0.5) * vox
    fm = PL.face_mask(shape, vox)

    def in_faces(p: np.ndarray) -> np.ndarray:
        return np.all((p - lo_face >= PL.FACE_MM) & (hi_face - p >= PL.FACE_MM), axis=1)

    out = []
    for name, normal in (("plane straight", (1.0, 0.0, 0.0)), ("plane oblique", OBLIQUE)):
        n = np.asarray(normal, np.float64)
        n = n / np.linalg.norm(n)
        phi = PL.plane_field(shape, vox, n, mid)

        def exact(x: np.ndarray, n: np.ndarray = n) -> np.ndarray:
            return np.asarray((x - mid) @ n)

        def select(ijk: np.ndarray, x: np.ndarray, n: np.ndarray = n) -> np.ndarray:
            foot = x - ((x - mid) @ n)[:, None] * n
            return np.asarray(fm[tuple(ijk.T)] & in_faces(foot))

        r = _check(name, phi, vox, exact, select)
        r["Normal"] = n.tolist()
        out.append(r)
    for inside in (True, False):
        phi = PL.sphere_field(shape, vox, mid, SPHERE_R, tissue_inside=inside)

        def exact_s(x: np.ndarray) -> np.ndarray:
            return np.asarray(np.abs(SPHERE_R - np.linalg.norm(x - mid, axis=1)))

        def all_(ijk: np.ndarray, x: np.ndarray) -> np.ndarray:
            return np.ones(len(ijk), bool)

        r = _check(f"sphere tissue {'inside' if inside else 'outside'}", phi, vox, exact_s, all_)
        r["Radius"] = SPHERE_R
        out.append(r)
    return out


# ------------------------------------------------------------------ main

def main(box_dir: Path, surf_dir: Path, out_root: Path, fig_dir: Path) -> None:
    box_name = Path(box_dir).name
    settings = {"OmegaMM": TL.OMEGA_MM, "K": TL.K_FACES, "KCompare": K_COMPARE,
                "KSample": K_SAMPLE, "KSampleSeed": 0, "CheckGrid": CHECK_N,
                "CheckTolerance": CHECK_TOL, "SphereRadius": SPHERE_R, "Oblique": OBLIQUE}
    run = PL.Run(Path(out_root) / "D0", settings)
    run.note("D0: depth = closest_on distance (k = 24) from each Ω voxel centre to the mesh; τ = −D0.")

    box = PL.load_box(box_dir)
    patch = PL.patch_mask(box)
    surf = TL.load_surface(surf_dir, box)
    run.count(Shape=list(box.shape), Vertices=int(len(surf.V_mm)), Faces=int(len(surf.F)), **box.specks)

    # code checks
    t0 = time.time()
    checks = code_checks(box.vox)
    run.rec["CodeChecks"] = checks
    for c in checks:
        run.note(f"check {c['Name']}: max error {c['MaxError']:.5f} mm over {c['ComparedVoxels']} voxels, "
                 f"{'passed' if c['Passed'] else 'FAILED'}")
    run.count(CodeCheckSeconds=round(time.time() - t0, 2))

    # Ω and D0
    t0 = time.time()
    om = TL.omega(surf, box.vox)
    run.count(OmegaSeconds=round(time.time() - t0, 2))
    tau = om.to_grid(-om.d0)
    TL.write_field(Path(out_root) / "D0", TL.TAU, tau, box)
    np.savez(Path(out_root) / "D0" / "g_d0.npz", ijk=om.ijk.astype(np.int32), lo=box.lo,
             g=om.g.astype(np.float32), Q=om.Q, d0=om.d0, face=om.face)
    in_patch = patch[tuple(om.ijk.T)]
    run.count(OmegaVoxels=om.n, OmegaVoxelsInPatch=int(in_patch.sum()),
              PatchVoxels=int(patch.sum()), PatchVoxelsNotInOmega=int((patch & ~om.mask).sum()),
              PatchVoxelsOutsideSurface=int((patch & (surf.phi <= 0)).sum()),
              D0Percentiles=pct(om.d0), D0PercentilesInPatch=pct(om.d0[in_patch]),
              ZeroLengthG=int((np.linalg.norm(om.g, axis=1) == 0).sum()))

    # k = 24 against k = 96
    t0 = time.time()
    rng = np.random.default_rng(0)
    pick = rng.choice(om.n, size=min(K_SAMPLE, om.n), replace=False)
    _, d96, f96 = surf.closest(om.ijk[pick], k=K_COMPARE)
    diff = np.abs(d96 - om.d0[pick])
    run.count(KCompare={"Sample": int(len(pick)), "MaxAbsDifference": float(diff.max()),
                        "Differ": int((diff > 0).sum()), "DifferAbove1e-6": int((diff > 1e-6).sum()),
                        "FaceDiffers": int((f96 != om.face[pick]).sum()),
                        "Seconds": round(time.time() - t0, 2)})
    run.note(f"k 24 vs 96: max |Δd| = {diff.max():.3g} mm on {len(pick)} voxels")

    fig = Path(fig_dir) / f"D0-{box_name}.png"
    TL.level_figure(box, {"D0": tau}, surf.phi, fig,
                    title=f"D0 ({box_name}): depth level lines every 0.25 mm, surface cyan")
    run.count(Figure=str(fig))
    run.done()
    print(f"D0 done: Ω {om.n} voxels")

    # R1
    run1 = PL.Run(Path(out_root) / "R1", {"HalfVoxel": PL.H / 2, "Domain": "cortex label ∩ Ω",
                                          "Levels": R1_LEVELS.round(2).tolist()})
    run1.note("R1 = D0 / (D0 + d_wm) on cortex ∩ Ω; d_wm = EDT (mm) to the nearest WM voxel centre "
              "in the box − h/2 (0.08 mm).")
    dwm = ndi.distance_transform_edt(~box.wm, sampling=box.vox) - PL.H / 2
    dom = box.cortex & om.mask
    d0g = om.to_grid(om.d0)
    frac = np.full(box.shape, np.nan)
    frac[dom] = d0g[dom] / (d0g[dom] + dwm[dom])
    TL.write_field(Path(out_root) / "R1", TL.FRACTION, frac, box)
    inside = surf.phi > 0
    fv = frac[dom]
    run1.count(Shape=list(box.shape), WMVoxels=int(box.wm.sum()), CortexVoxels=int(box.cortex.sum()),
               DomainVoxels=int(dom.sum()),
               CortexInsideSurfaceNotInOmega=int((box.cortex & inside & ~om.mask).sum()),
               CortexOutsideSurface=int((box.cortex & ~inside).sum()),
               DomainVoxelsInPatch=int((dom & patch).sum()),
               PatchVoxelsNotInDomain=int((patch & ~dom).sum()),
               NonFinite=int((~np.isfinite(fv)).sum()),
               FractionPercentiles=pct(fv[np.isfinite(fv)]),
               FractionPercentilesInPatch=pct(frac[dom & patch]),
               DwmPercentilesInDomain=pct(dwm[dom]))
    fig1 = Path(fig_dir) / f"R1-{box_name}.png"
    TL.level_figure(box, {"R1": frac}, surf.phi, fig1, levels=R1_LEVELS,
                    title=f"R1 ({box_name}): fraction level lines 0.1 … 0.9, surface cyan")
    run1.count(Figure=str(fig1))
    run1.done()
    print("R1 done")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*(Path(a) for a in sys.argv[1:]))
