"""Work item 2 of docs/plans/patch-outside-in.md: S1, the half level of the
medium fraction m.

    patch_surface_s1.py BOX_DIR S0_DIR NOISE OUT_ROOT SHARED_DIR FIG_DIR

- BOX_DIR: a crop set of work item 1; S0_DIR: patch_surface_s0.py's OUT_DIR
  for the same box (its field.nii.gz is φ₀); NOISE: the noise file
  (orient-noise/1);
- OUT_ROOT: m-echo1.nii.gz and m-echoes123.nii.gz (the medium fraction, not
  clipped, float32 on the box's grid; S2 and S3 read the three-echo one), and
  one directory per variant, OUT_ROOT/S1-echo1 and OUT_ROOT/S1-echoes123, each
  with field.nii.gz (φ₁), surface_step-NNN.surf.gii and run.json;
- SHARED_DIR: the surfaces again, for the viewer's --sigma-dir, with key.json;
- FIG_DIR: <variant>-<boxname>.png (the variant's outline with S0 for
  reference, over echo 1, three planes through the centre) and
  m-<boxname>.png (m of both variants in the three planes).

The model (the plan's S1 section):
- sd = the signed distance to the label's face in voxels
  (patch_surface_lib.label_distance: antialias.signed_distance of the
  tissue, ±1/2 next to the face, > 0 in tissue);
- B_e = the median of echo e over the outside voxels more than 3 voxels from
  tissue, read as sd < −3;
- L_e = the normalised Gaussian mean G(I_e c) / G(c) of the magnitude of echo
  e (not its log) over the interior cortex c = cortex label & sd > 3, with
  orient's Gaussian (σ = orient.SIGMA = 0.64 mm, orient._kernels: taps per
  axis from the voxel size, truncated at 3 σ, sum 1, zero outside the box).
  The Gaussian's weight is G(c). Where G(c) < 1e-3, L_e is the value at the
  nearest voxel (Euclidean, in voxels) with G(c) ≥ 1e-3;
- m_e = (L_e − I_e) / (L_e − B_e); three echoes: a = L − B, r = L − I,
  m = aᵀC⁻¹r / aᵀC⁻¹a, C = diag(σ) R diag(σ) with σ, R the noise file's
  thermal SDs and correlation (one C for the whole box). m is not clipped;
  it is computed at every voxel of the box.

φ₁ (per variant, with its m):
- band = patch_surface_lib.band (|sd| ≤ 4);
- outside = connected_outside(band, band & (m > 0.5), φ₀ < 0): the
  6-connected parts of {band, m > 0.5} ∪ {beyond the band, φ₀ < 0} that hold
  a voxel beyond the band;
- in the band φ₁ = 0.5 − m, except the band voxels with m > 0.5 that are not
  in the outside, which get |0.5 − m| (made tissue); beyond the band
  φ₁ = ±0.5 with φ₀'s sign.
φ₁ is a voxel field, not a distance: its values in the band are 0.5 − m and
beyond it ±0.5. Its zero level, by marching tetrahedra, is the surface.

Readings taken where the plan is open (stated in run.json too): "more than 3
voxels" is |sd| > 3 on antialias's signed distance (the plan's convention
for distances to the label's face); the band voxels made tissue are counted
in the band only; a voxel with NaN m (L_e = B_e) would take no sign (none is
expected; the count is reported).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from scipy import ndimage as ndi

import patch_lib as PL
import patch_surface_lib as SL
from baillarger import orient
from baillarger.orient_noise import read_noise

#: B_e and the interior cortex: more than this many voxels from the label's face
FAR_VOX = 3.0
#: below this Gaussian weight, L_e is the nearest well-weighted voxel's value
MIN_WEIGHT = 1e-3
#: the half level of m
HALF = 0.5
#: φ₁ beyond the band
BEYOND = 0.5
PCTS = (1, 5, 10, 25, 50, 75, 90, 95, 99)
VARIANTS = ("S1-echo1", "S1-echoes123")


def levels(box: PL.PatchBox, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """B (E,), L (E, ...), the fill mask (weight < MIN_WEIGHT) and counts."""
    I = box.echoes.astype(np.float64)
    far_out = sd < -FAR_VOX
    B = np.array([np.median(I[e][far_out]) for e in range(len(I))])
    interior = box.cortex & (sd > FAR_VOX)
    k = orient._kernels(orient.SIGMA, box.vox)
    w = orient.separable(interior.astype(np.float64), k)
    ok = w >= MIN_WEIGHT
    fill = ~ok
    # the nearest voxel with weight >= MIN_WEIGHT, for every voxel
    idx = ndi.distance_transform_edt(fill, return_distances=False, return_indices=True)
    L = np.empty_like(I)
    for e in range(len(I)):
        num = orient.separable(I[e] * interior, k)
        with np.errstate(invalid="ignore", divide="ignore"):
            le = np.where(ok, num / w, np.nan)
        L[e] = le[tuple(idx)]
    info = dict(FarOutsideVoxels=int(far_out.sum()), InteriorCortexVoxels=int(interior.sum()),
                KernelTaps=[len(x) for x in k])
    return B, L, fill, info


def medium_fraction(I: np.ndarray, L: np.ndarray, B: np.ndarray, Cinv: np.ndarray | None) -> np.ndarray:
    """m of one echo (I, L of shape (1, ...), Cinv None) or of the echoes
    together (aᵀC⁻¹r / aᵀC⁻¹a)."""
    a = L - B.reshape((-1,) + (1,) * (L.ndim - 1))
    r = L - I
    with np.errstate(invalid="ignore", divide="ignore"):
        if Cinv is None:
            return r[0] / a[0]
        Ca = np.einsum("ef,f...->e...", Cinv, a)
        return (Ca * r).sum(0) / (Ca * a).sum(0)


def phi1(m: np.ndarray, phi0: np.ndarray, bnd: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """φ₁, the outside of the connection rule and the voxels it made tissue."""
    dark = bnd & (m > HALF)
    outside = SL.connected_outside(bnd, dark, phi0 < 0)
    made = dark & ~outside
    f = np.where(bnd, HALF - m, np.where(phi0 > 0, BEYOND, -BEYOND))
    f = np.where(made, np.abs(HALF - m), f)
    return f.astype(np.float32), outside, made


def m_figure(box: PL.PatchBox, ms: dict[str, np.ndarray], phi0: np.ndarray, path: Path, title: str) -> Path:
    """m of each variant (rows) in the three planes through the centre, with
    S0's outline; colour range −0.25 to 1.25 (display only)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = "ijk"
    c = box.centre
    fig, axs = plt.subplots(len(ms), 3, figsize=(21, 7 * len(ms)), squeeze=False)
    for r, (name, m) in enumerate(ms.items()):
        for ax in range(3):
            o = [d for d in range(3) if d != ax]
            sl: list = [slice(None)] * 3
            sl[ax] = int(c[ax])
            t = tuple(sl)
            ext = [box.lo[o[0]] - 0.5, box.lo[o[0]] + box.shape[o[0]] - 0.5,
                   box.lo[o[1]] - 0.5, box.lo[o[1]] + box.shape[o[1]] - 0.5]
            X = np.arange(box.shape[o[0]]) + box.lo[o[0]]
            Y = np.arange(box.shape[o[1]]) + box.lo[o[1]]
            p = axs[r, ax]
            im = p.imshow(m[t].T, cmap="coolwarm", origin="lower", extent=ext, vmin=-0.25, vmax=1.25,
                          interpolation="nearest")
            f = phi0[t]
            if (f > 0).any() and (f <= 0).any():
                p.contour(X, Y, f.T, [0.0], colors="black", linewidths=0.6)
            p.set_title(f"m ({name}), {names[ax]} = {int(c[ax]) + box.lo[ax]}; black: S0", fontsize=10)
            p.set_xlabel(names[o[0]])
            p.set_ylabel(names[o[1]])
            fig.colorbar(im, ax=p, fraction=0.04)
    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=70)
    plt.close()
    return path


def main(argv: list[str]) -> None:
    if len(argv) != 6:
        raise SystemExit(__doc__)
    box_dir, s0_dir, noise_path, root, shared, figs = (Path(a) for a in argv)
    boxname = box_dir.resolve().name
    settings = dict(FarVoxels=FAR_VOX, Sigma_mm=orient.SIGMA, Truncate=orient.TRUNCATE,
                    MinWeight=MIN_WEIGHT, Half=HALF, Beyond=BEYOND, BandVoxels=SL.BAND_VOX,
                    Readings=["more than 3 voxels from tissue: sd < -3; interior cortex: cortex & sd > 3, "
                              "sd = antialias.signed_distance(tissue) (+-1/2 next to the face)",
                              "L_e: normalised Gaussian mean of the magnitude (not the log)",
                              "Gaussian weight = G(interior cortex) with orient's normalised taps",
                              "nearest voxel: Euclidean in voxel units (distance_transform_edt indices)",
                              "C = diag(sigma) R diag(sigma), one for the whole box",
                              "m computed at every voxel of the box, not clipped"])
    runs = {v: PL.Run(root / v, {"Candidate": v, **settings}) for v in VARIANTS}

    box = PL.load_box(box_dir)
    phi0 = SL.read_field(s0_dir)
    sd = SL.label_distance(box)
    bnd = np.abs(sd) <= SL.BAND_VOX
    noise = read_noise(noise_path)
    C = np.diag(noise.sigma) @ noise.R @ np.diag(noise.sigma)
    Cinv = np.linalg.inv(C)

    B, L, fill, info = levels(box, sd)
    I = box.echoes.astype(np.float64)
    ms = {"S1-echo1": medium_fraction(I[:1], L[:1], B[:1], None),
          "S1-echoes123": medium_fraction(I, L, B, Cinv)}
    box.save(root / "m-echo1.nii.gz", ms["S1-echo1"])
    box.save(root / "m-echoes123.nii.gz", ms["S1-echoes123"])

    common = dict(Shape=list(box.shape), **box.specks, **info,
                  B=B.tolist(),
                  NoiseSigma=noise.sigma.tolist(), NoiseR=noise.R.tolist(), C=C.tolist(),
                  BandVoxels=int(bnd.sum()),
                  BandShareLFromNearestFill=float(fill[bnd].mean()),
                  BoxShareLFromNearestFill=float(fill.mean()),
                  LMedianInBand=[float(np.median(L[e][bnd])) for e in range(len(L))])
    for v in VARIANTS:
        run = runs[v]
        m = ms[v]
        mb = m[bnd]
        fin = mb[np.isfinite(mb)]
        f1, outside, made = phi1(m, phi0, bnd)
        run.count(**common,
                  MFile=str(root / ("m-echo1.nii.gz" if v == "S1-echo1" else "m-echoes123.nii.gz")),
                  MNaNInBand=int((~np.isfinite(mb)).sum()),
                  MPercentilesInBand={str(p): float(x) for p, x in zip(PCTS, np.percentile(fin, PCTS))},
                  BandDarkVoxels=int((bnd & (m > HALF)).sum()),
                  MadeTissueByConnection=int(made.sum()),
                  OutsidePiecesConnected=SL.outside_pieces(outside))
        s = SL.write_surface(root / v, v, f1, box, shared)
        run.count(Vertices=int(len(s.V_mm)), Faces=int(len(s.F)),
                  SignChanges=SL.sign_changes(f1, box, bnd))
        p = SL.outline_figure(box, {"S0": phi0, v: f1}, figs / f"{v}-{boxname}.png", echo=0,
                              title=f"{v} with S0, {boxname}")
        run.count(Figure=str(p))
        del f1, outside, made
    p = m_figure(box, ms, phi0, figs / f"m-{boxname}.png", f"medium fraction m, {boxname}")
    for v in VARIANTS:
        runs[v].count(MFigure=str(p))
        print(runs[v].done())


if __name__ == "__main__":
    main(sys.argv[1:])
