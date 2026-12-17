"""S2c and S3c of docs/plans/patch-outside-in.md (work item 2): the connection
rule on the result of S2 and of S3, a step decided by the planning session
after the first runs (the plan applied the rule to S1 only).

    patch_surface_conn.py BOX_DIR ITEM2_BOX_DIR SHARED_DIR FIG_DIR SOURCE [SOURCE ...]

SOURCE is a candidate of ITEM2_BOX_DIR: S2 → S2c, S3-echoes23 → S3c-echoes23,
S3-echoes123 → S3c-echoes123. The new run is ITEM2_BOX_DIR/<name>
(field.nii.gz, surface_step-NNN.surf.gii, run.json); its surface also goes
to SHARED_DIR (key.json). FIG_DIR/<name>-<box>.png: its outline, the source's
and S0's over echo 1 (patch_surface_lib.outline_figure).

The rule (patch_surface_lib.connection_rule): every 6-connected piece of
{φ < 0} that holds no voxel beyond the band is made tissue, φ = |φ|; no
re-solve. For S3, φ < 0 is P(outside) > 0.5 in the walker's domain, and
beyond the domain φ keeps φ₀'s sign, so "a voxel beyond the band" includes
the walker's ring. Counts: the pieces and voxels changed, those within 1 mm
of the patch (distance from a voxel centre to the nearest patch voxel centre,
box voxel sizes), and patch_surface_lib.sign_changes for the source and the
new field.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import patch_lib as PL
import patch_surface_lib as SL
from scipy import ndimage as ndi

NEAR_PATCH_MM = 1.0


def conn_name(source: str) -> str:
    return "S2c" if source == "S2" else source.replace("S3-", "S3c-")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("box_dir", type=Path)
    ap.add_argument("item2_box_dir", type=Path)
    ap.add_argument("shared_dir", type=Path)
    ap.add_argument("fig_dir", type=Path)
    ap.add_argument("sources", nargs="+")
    a = ap.parse_args()

    boxname = Path(a.box_dir).resolve().name
    box = PL.load_box(a.box_dir)
    patch = PL.patch_mask(box)
    near = ndi.distance_transform_edt(~patch, sampling=box.vox) <= NEAR_PATCH_MM
    bnd = SL.band(box)
    phi0 = SL.read_field(a.item2_box_dir / "S0")
    for src in a.sources:
        name = conn_name(src)
        phi = SL.read_field(a.item2_box_dir / src)
        out = a.item2_box_dir / name
        run = PL.Run(out, dict(Variant=name, Source=src, Rule="pieces of {φ < 0} with no voxel beyond the band → φ = |φ|",
                               BandVox=SL.BAND_VOX, NearPatchMM=NEAR_PATCH_MM,
                               DecidedBy="planning session (deviation from the plan)"))
        new, changed, npieces = SL.connection_rule(phi, bnd)
        lab, _ = ndi.label(changed)
        run.count(
            PiecesChanged=npieces, VoxelsChanged=int(changed.sum()),
            PiecesChangedNearPatch=int(np.unique(lab[changed & near]).size),
            VoxelsChangedNearPatch=int((changed & near).sum()),
            VoxelsChangedInPatch=int((changed & patch).sum()),
            VoxelsChangedInBand=int((changed & bnd).sum()),
            Source={k: v for k, v in SL.sign_changes(phi, box, bnd).items()},
            New={k: v for k, v in SL.sign_changes(new, box, bnd).items()},
        )
        s = SL.write_surface(out, name, new, box, a.shared_dir, {"Source": src})
        run.count(SurfaceVertices=len(s.V_mm), SurfaceFaces=len(s.F))
        fig = SL.outline_figure(box, {"S0": phi0, src: phi, name: new},
                                a.fig_dir / f"{name}-{boxname}.png", echo=0,
                                title=f"{name} (connection rule on {src}), {src} and S0, box {boxname}")
        run.setting(Figure=str(fig))
        run.done()
        print(f"{name}: {run.rec['Counts']}", flush=True)


if __name__ == "__main__":
    main()
