"""Work item 2 of docs/plans/patch-outside-in.md, candidate S2: a smooth field
with signs held only where the image is sure.

    patch_surface_s2.py BOX_DIR ITEM2_BOX_DIR OUT_DIR SHARED_DIR FIG_DIR

BOX_DIR: the crop set of work item 1 (patch_crop.py). ITEM2_BOX_DIR: item 2's
outputs for the same box: m-echoes123.nii.gz (S1's three-echo medium
fraction), S1-echoes123/field.nii.gz (S1's three-echo field) and
S0/field.nii.gz (for the figure only). OUT_DIR: this run's field, surface and
run.json. SHARED_DIR: the viewer's --sigma-dir (step 3). FIG_DIR: the figure
S2-<boxname>.png, boxname the last part of BOX_DIR.

As the plan says (Step 1, S2):
- the mask is S1's tissue (three echoes): φ₁ > 0;
- the unsigned voxels are the band voxels (patch_surface_lib.band: the
  label's band, |label signed distance| <= 4 voxels) with 0.1 < m < 0.9,
  m the three-echo m;
- φ₂ = antialias.thin_plate(S1 tissue, dev, unsigned=those voxels), every
  other argument at its default (band 5, eps 0.02, tol 3e-6, max_iter 6000).
  There is no data term.

Readings taken (the most literal ones):
- "S1's tissue" is φ₁ > 0 strictly (φ₁ = 0 is outside).
- m is used as written, not clipped; a NaN m fails both inequalities and its
  voxel keeps its sign (the count of NaN m in the band is reported).
- The device is backend.device(None) (BAILLARGER_DEVICE, else the best one
  here); its name is in run.json.
- Unsigned voxels beyond thin_plate's own band (|signed_distance(S1 tissue)|
  > 5) are not solved: thin_plate gives them sd, so they keep S1's sign. Their
  count is reported, not changed.
- The sign comparison with S1's tissue uses φ₂ > 0 as tissue; "elsewhere" is
  every voxel of the box that is not unsigned.
- sign_changes is patch_surface_lib.sign_changes against the label, with the
  label's band (the same band as the unsigned voxels').
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

import patch_lib as PL
import patch_surface_lib as SL
from baillarger import antialias, backend

NAME = "S2"
#: the unsigned voxels: band voxels with M_LO < m < M_HI
M_LO, M_HI = 0.1, 0.9


def main() -> None:
    if len(sys.argv) != 6:
        sys.exit(__doc__)
    box_dir, item2, out, shared, figs = (Path(a) for a in sys.argv[1:])
    run = PL.Run(out, dict(Candidate=NAME, MLo=M_LO, MHi=M_HI, BandVox=SL.BAND_VOX,
                           ThinPlateBand=antialias.BAND, Eps=antialias.EPS,
                           Tol=antialias.TOL, MaxIter=antialias.MAX_ITER))
    box = PL.load_box(box_dir)
    run.count(**box.specks)
    phi1 = SL.read_field(item2 / "S1-echoes123")
    m = PL.load_nifti(item2 / "m-echoes123.nii.gz")
    for a, n in ((phi1, "S1 field"), (m, "m")):
        if a.shape != box.shape:
            raise ValueError(f"{n} {a.shape} is not on the box's grid {box.shape}")
    mask = phi1 > 0
    bnd = SL.band(box)
    unsigned = bnd & (m > M_LO) & (m < M_HI)
    sd = antialias.signed_distance(mask, antialias.BAND + 3.0)
    beyond = unsigned & (np.abs(sd) > antialias.BAND)
    run.count(
        BoxVoxels=int(np.prod(box.shape)),
        S1TissueVoxels=int(mask.sum()),
        BandVoxels=int(bnd.sum()),
        BandMNaN=int((bnd & np.isnan(m)).sum()),
        UnsignedVoxels=int(unsigned.sum()),
        UnsignedS1Tissue=int((unsigned & mask).sum()),
        UnsignedS1Outside=int((unsigned & ~mask).sum()),
        UnsignedBeyondThinPlateBand=int(beyond.sum()),
    )

    dev = backend.device(None)
    run.setting(Device=dev.name)
    t0 = time.perf_counter()
    phi2, solve = antialias.thin_plate(mask, dev, unsigned=unsigned)
    run.count(Solve=dict(solve.summary(), Seconds=round(solve.seconds, 2)),
              SolveWallSeconds=round(time.perf_counter() - t0, 2))
    if not solve.converged:
        run.note(f"thin_plate did not converge: {solve.summary()}")

    t2 = phi2 > 0
    differs = t2 != mask
    run.count(
        SignDiffersFromS1Unsigned=int((differs & unsigned).sum()),
        SignDiffersFromS1Elsewhere=int((differs & ~unsigned).sum()),
        UnsignedS1TissueToOutside=int((unsigned & mask & ~t2).sum()),
        UnsignedS1OutsideToTissue=int((unsigned & ~mask & t2).sum()),
        PhiZeroVoxels=int((phi2 == 0).sum()),
        **{f"VsLabel{k}": v for k, v in SL.sign_changes(phi2, box, bnd).items()},
        **{f"S1VsLabel{k}": v for k, v in SL.sign_changes(phi1, box, bnd).items()},
    )
    if (differs & ~unsigned).any():
        run.note("sign of φ₂ differs from S1's tissue at signed voxels: unexpected")

    s = SL.write_surface(out, NAME, phi2, box, shared,
                         dict(Unsigned=f"label band & {M_LO} < m < {M_HI}"))
    run.count(SurfaceVertices=len(s.V_mm), SurfaceFaces=len(s.F))

    fields = {"S0": SL.read_field(item2 / "S0"), "S1-echoes123": phi1, NAME: phi2}
    boxname = box_dir.resolve().name
    fig = SL.outline_figure(box, fields, figs / f"{NAME}-{boxname}.png", echo=0,
                            title=f"S2 ({boxname}): thin plate, unsigned where 0.1 < m < 0.9; "
                                  "S0 and S1-echoes123 for reference")
    run.setting(Figure=str(fig))
    print(run.done(), flush=True)


if __name__ == "__main__":
    main()
