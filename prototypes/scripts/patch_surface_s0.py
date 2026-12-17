"""Work item 2 of docs/plans/patch-outside-in.md: S0, the label's face (the
baseline surface).

    patch_surface_s0.py BOX_DIR OUT_DIR SHARED_DIR FIG_DIR

- BOX_DIR: a crop set of work item 1 (patch_crop.py's OUT_DIR/box or /large);
- φ₀ = antialias.thin_plate(tissue, dev), tissue as patch_lib makes it (every
  label but 0, with the specks), dev = backend.device(None);
- OUT_DIR: field.nii.gz, surface_step-000.surf.gii and run.json (the solve's
  summary, the mesh's vertex and face counts, the sign_changes counts of φ₀
  against the label, which are all expected to be 0 for S0, and the specks);
- SHARED_DIR: the surface again, for the viewer's --sigma-dir, with key.json;
- FIG_DIR: S0-<boxname>.png, the outline of S0 over echo 1 in the three
  planes through the centre (boxname = BOX_DIR's last part).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import patch_lib as PL
import patch_surface_lib as SL
from baillarger import antialias, backend


def main(argv: list[str]) -> None:
    if len(argv) != 4:
        raise SystemExit(__doc__)
    box_dir, out, shared, figs = (Path(a) for a in argv)
    boxname = box_dir.resolve().name
    run = PL.Run(out, {"Candidate": "S0", "Band": antialias.BAND, "Eps": antialias.EPS,
                              "Tol": antialias.TOL, "MaxIter": antialias.MAX_ITER,
                              "BandVoxels": SL.BAND_VOX})
    box = PL.load_box(box_dir)
    run.count(Shape=list(box.shape), **box.specks)
    dev = backend.device(None)
    run.setting(Device=dev.name)
    phi0, solve = antialias.thin_plate(box.tissue, dev)
    run.count(Solve={**solve.summary(), "Seconds": round(solve.seconds, 2)})
    s = SL.write_surface(out, "S0", phi0, box, shared)
    run.count(Vertices=int(len(s.V_mm)), Faces=int(len(s.F)))
    sc = SL.sign_changes(phi0, box, SL.band(box))
    run.count(SignChanges=sc)
    nonzero = {k: v for k, v in sc.items() if k in ("OutsideToTissue", "TissueToOutside",
                                                     "BandEdgeSignDiffers") and v}
    if nonzero:
        run.note(f"S0 differs in sign from the label: {nonzero}")
    if sc["OutsidePiecesLabel"] != sc["OutsidePiecesField"]:
        run.note(f"outside pieces: label {sc['OutsidePiecesLabel']}, φ₀ {sc['OutsidePiecesField']}")
    fig = SL.outline_figure(box, {"S0": phi0}, figs / f"S0-{boxname}.png", echo=0,
                            title=f"S0 (the label's face), {boxname}")
    run.count(Figure=str(fig))
    print(run.done())


if __name__ == "__main__":
    main(sys.argv[1:])
