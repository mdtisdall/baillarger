"""S3 of docs/plans/patch-outside-in.md (work item 2): two classes by the
random walker.

    patch_surface_s3.py BOX_DIR ITEM2_BOX_DIR OUT_ROOT SHARED_DIR FIG_DIR

BOX_DIR: the crop set of work item 1 (patch_crop.py). ITEM2_BOX_DIR: S1's
three-echo medium fraction m-echoes123.nii.gz and S0's field S0/field.nii.gz.
OUT_ROOT/S3-echoes23 and OUT_ROOT/S3-echoes123: the runs (field.nii.gz,
surface_step-NNN.surf.gii, run.json). SHARED_DIR: the viewer's --sigma-dir
(key.json). FIG_DIR/<variant>-<boxname>.png: the outlines of the variant and
S0 over echo 1 in the three planes through the centre.

The method, as the plan says it, with the readings taken here:

- The band is patch_surface_lib.band (|d| <= 4 voxels, d the signed distance
  to the label's face). The random walker's domain is the band plus 2 voxels:
  |d| <= 6 with the same d. Voxels beyond it are inactive in the solve
  (label -1 in skimage's random_walker).
- Seeds in the band: tissue where m < 0.1; outside where m > 0.9 and the
  voxel is in the outside of S1's connection rule,
  connected_outside(band, band & (m > 0.5), φ₀ < 0). m is S1's three-echo m
  in both variants. A band voxel with m > 0.9 that is not in that outside is
  not a seed (it is unlabelled), and a band voxel with 0.1 <= m <= 0.9 is
  unlabelled.
- The 2 voxels beyond the band (in the band plus 2, not in the band) are
  seeds of the label's class: tissue where box.tissue (every label but 0,
  with the specks), outside elsewhere. Reading: "the label's class" is the
  label itself, not φ₀'s sign; the voxels where the two differ there are
  counted (RingLabelPhi0SignDiffers).
- The features as in label_grow.grow: each echo is log(max(e, 1)), scaled by
  its 2nd and 98th percentiles over the solve's free area. Reading: grow's
  "area" (the voxels whose labels it decides) is here the band, so the
  percentiles are over the band. β = label_grow.Settings().beta, mode "cg_j",
  tol 1e-5, channel_axis -1, return_full_prob: grow's call. The whole box is
  passed to random_walker (the voxels beyond the band plus 2 are inactive),
  so skimage's data.std() in its weights is over the whole box, as grow's
  is over its whole box. With three channels skimage's own factor
  1/sqrt(channels) differs from two channels' (its convention, not a change
  of β). Warnings of random_walker go to run.json's notes.
- φ₃ = 0.5 − P(outside) in the band plus 2. Beyond it the field keeps the
  label's sign: ± 0.5 with φ₀'s sign, as S1 does beyond its band. An
  unlabelled voxel that skimage cannot reach from a seed (its probabilities
  are all 0) also takes ± 0.5 with φ₀'s sign; their number is reported
  (Unreachable).
- Two variants: echoes 2 and 3 (as the brush), and echoes 1, 2 and 3.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import patch_lib as PL
import patch_surface_lib as SL

from baillarger.label_grow import Settings as GrowSettings

#: the random walker's domain: this many voxels beyond the band
RING_VOX = 2.0
#: seed thresholds on m
TISSUE_BELOW = 0.1
OUTSIDE_ABOVE = 0.9
#: S1's connection rule's threshold on m
DARK_ABOVE = 0.5
#: label_grow.grow's call
BETA = GrowSettings().beta
MODE = "cg_j"
TOL = 1e-5
PERCENTILES = (2.0, 98.0)
VARIANTS = {"S3-echoes23": (1, 2), "S3-echoes123": (0, 1, 2)}
P_REPORT = (0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100)


def features(echoes: np.ndarray, which: tuple[int, ...], area: np.ndarray) -> np.ndarray:
    """label_grow.grow's scaling: log(max(e, 1)) per echo, scaled by its 2nd and
    98th percentiles over area. (X, Y, Z, channels)."""
    out = []
    for e in which:
        x = np.log(np.maximum(np.asarray(echoes[e], np.float64), 1.0))
        a, b = np.percentile(x[area], PERCENTILES)
        out.append((x - a) / max(b - a, 1e-6))
    return np.stack(out, -1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("box_dir", type=Path)
    ap.add_argument("item2_box_dir", type=Path)
    ap.add_argument("out_root", type=Path)
    ap.add_argument("shared_dir", type=Path)
    ap.add_argument("fig_dir", type=Path)
    a = ap.parse_args()
    from skimage.segmentation import random_walker

    boxname = Path(a.box_dir).resolve().name
    box = PL.load_box(a.box_dir)
    m = PL.load_nifti(a.item2_box_dir / "m-echoes123.nii.gz")
    phi0 = SL.read_field(a.item2_box_dir / "S0")
    if m.shape != box.shape or phi0.shape != box.shape:
        raise ValueError(f"shapes: box {box.shape}, m {m.shape}, φ₀ {phi0.shape}")

    d = SL.label_distance(box)
    band = np.abs(d) <= SL.BAND_VOX
    domain = np.abs(d) <= SL.BAND_VOX + RING_VOX
    ring = domain & ~band
    label_out = phi0 < 0
    conn_out = SL.connected_outside(band, band & (m > DARK_ABOVE), label_out)

    seed_t_band = band & (m < TISSUE_BELOW)
    seed_o_band = band & (m > OUTSIDE_ABOVE) & conn_out
    seed_t_ring = ring & box.tissue
    seed_o_ring = ring & ~box.tissue
    labels = np.full(box.shape, -1, np.int32)
    labels[domain] = 0
    labels[seed_t_band | seed_t_ring] = 1
    labels[seed_o_band | seed_o_ring] = 2
    unlabelled = labels == 0
    beyond = np.where(phi0 > 0, 0.5, -0.5).astype(np.float32)

    seeds = dict(
        BandVoxels=int(band.sum()), DomainVoxels=int(domain.sum()), RingVoxels=int(ring.sum()),
        SeedTissueBand=int(seed_t_band.sum()), SeedOutsideBand=int(seed_o_band.sum()),
        SeedTissueRing=int(seed_t_ring.sum()), SeedOutsideRing=int(seed_o_ring.sum()),
        SeedTissue=int((labels == 1).sum()), SeedOutside=int((labels == 2).sum()),
        Unlabelled=int(unlabelled.sum()),
        BandMAbove09NotConnected=int((band & (m > OUTSIDE_ABOVE) & ~conn_out).sum()),
        RingLabelPhi0SignDiffers=int((ring & (box.tissue != (phi0 > 0))).sum()),
        BoxTissuePhi0SignDiffers=int((box.tissue != (phi0 > 0)).sum()),
    )

    for name, which in VARIANTS.items():
        out = a.out_root / name
        run = PL.Run(out, dict(
            Variant=name, Echoes=[e + 1 for e in which], BandVox=SL.BAND_VOX, RingVox=RING_VOX,
            TissueSeedMBelow=TISSUE_BELOW, OutsideSeedMAbove=OUTSIDE_ABOVE,
            ConnectionRuleMAbove=DARK_ABOVE, Beta=BETA, Mode=MODE, Tol=TOL,
            FeaturePercentiles=list(PERCENTILES), FeaturePercentileArea="band",
            M="m-echoes123.nii.gz (S1, three echoes)", BeyondDomain="±0.5 with φ₀'s sign",
            RingSeedClass="the label (box.tissue)"))
        run.count(**seeds, **box.specks)
        feats = features(box.echoes, which, band)
        t0 = time.time()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            prob = random_walker(feats, labels.copy(), beta=BETA, mode=MODE, tol=TOL,
                                 channel_axis=-1, return_full_prob=True)
        for w in caught:
            run.note(f"random_walker warning: {w.message}")
        rw_s = time.time() - t0
        del feats
        p_out = np.asarray(prob[1], np.float32)
        psum = prob.sum(0)
        unreach = unlabelled & (psum < 0.5)
        del prob, psum
        phi3 = beyond.copy()
        sel = domain & ~unreach
        phi3[sel] = (0.5 - p_out[sel]).astype(np.float32)
        pu = p_out[unlabelled & ~unreach]
        run.count(
            RandomWalkerSeconds=round(rw_s, 2), Unreachable=int(unreach.sum()),
            POutsideUnlabelledPercentiles={str(q): float(v) for q, v in
                                           zip(P_REPORT, np.percentile(pu, P_REPORT), strict=True)}
            if pu.size else {},
            UnlabelledPBetween01And09=int(((pu > 0.1) & (pu < 0.9)).sum()),
            UnlabelledPAbove05=int((pu > 0.5).sum()),
            UnlabelledPOutside01=int(((pu < 0) | (pu > 1)).sum()),
            **SL.sign_changes(phi3, box, band),
        )
        s = SL.write_surface(out, name, phi3, box, a.shared_dir,
                             {"Echoes": [e + 1 for e in which], "Beta": BETA})
        run.count(SurfaceVertices=len(s.V_mm), SurfaceFaces=len(s.F))
        fig = SL.outline_figure(box, {"S0": phi0, name: phi3},
                                a.fig_dir / f"{name}-{boxname}.png", echo=0,
                                title=f"{name} and S0 (φ = 0), box {boxname}")
        run.setting(Figure=str(fig))
        run.done()
        print(f"{name}: random walker {rw_s:.1f} s; {run.rec['Counts']}", flush=True)


if __name__ == "__main__":
    main()
