"""Work item 1 of docs/plans/patch-outside-in.md: the crops and the patch.

    patch_crop.py LABELS ECHO1 ECHO2 ECHO3 NOISE INPUTS_DIR OUT_DIR FIG_DIR
        --centre I J K [--boxes box,large]

- copies the noise file (orient-noise/1) into INPUTS_DIR;
- crops the box (centre +- 82 voxels) and the larger box (+- 107, cut at the
  grid's end) with crop.write_crop into OUT_DIR/box and OUT_DIR/large (the
  labels as they are: no label edits are read);
- the patch: the cortex voxels that fronts.march (identity metric, the cortex
  label as the mask, the centre voxel as the seed) reaches within 5 mm,
  written as patch.nii.gz in each box's directory, with run.json (its
  Settings.Centre is where the later scripts read the centre; its
  FacesCutByGrid: the faces where the grid ends inside the margin);
- the figure of the three planes through the centre with the patch outlined.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import patch_lib as L
from baillarger import crop as C
from baillarger.fronts.march import march
from baillarger.orient_noise import read_noise


def patch_of(b: L.PatchBox) -> tuple[np.ndarray, np.ndarray]:
    c = tuple(int(x) for x in b.centre)
    if not b.cortex[c]:
        raise SystemExit(f"the centre voxel {b.centre_grid} is not cortex (label {b.dseg[c]})")
    seeds = np.full(b.shape, -1, np.int64)
    seeds[c] = 0
    fr = march(np.eye(3), seeds, mask=b.cortex, spacing=b.vox)
    return fr.arrival <= L.PATCH_MM, fr.arrival


def planes_figure(b: L.PatchBox, patch: np.ndarray, path: Path) -> None:
    names = "ijk"
    c = b.centre
    fig, axs = plt.subplots(2, 3, figsize=(21, 14))
    for ax in range(3):
        o = [d for d in range(3) if d != ax]
        sl: list[slice | int] = [slice(None)] * 3
        sl[ax] = int(c[ax])
        t = tuple(sl)
        ext = [b.lo[o[0]] - 0.5, b.lo[o[0]] + b.shape[o[0]] - 0.5,
               b.lo[o[1]] - 0.5, b.lo[o[1]] + b.shape[o[1]] - 0.5]
        X = np.arange(b.shape[o[0]]) + b.lo[o[0]]
        Y = np.arange(b.shape[o[1]]) + b.lo[o[1]]
        for row, q in enumerate((0, 1)):
            p = axs[row, ax]
            im = b.echoes[q][t]
            p.imshow(im.T, cmap="gray", origin="lower", extent=ext, vmin=0,
                     vmax=np.percentile(im, 99.5), interpolation="nearest")
            for m, col in ((b.wm, "orange"), (~b.tissue, "cyan"), (patch, "yellow")):
                mm = m[t]
                if mm.any() and not mm.all():
                    p.contour(X, Y, mm.T.astype(float), [0.5], colors=col, linewidths=0.9)
            p.plot(b.centre_grid[o[0]], b.centre_grid[o[1]], "r+", ms=10)
            p.set_title(f"echo {q + 1}, {names[ax]} = {b.centre_grid[ax]}", fontsize=10)
            p.set_xlabel(names[o[0]])
            p.set_ylabel(names[o[1]])
    fig.suptitle("the box (centre ± 82 voxels): patch yellow, WM edge orange, outside edge cyan; "
                 "red + the centre voxel", fontsize=12)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=70)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("labels", "echo1", "echo2", "echo3", "noise", "inputs", "out", "figs"):
        ap.add_argument(x, type=Path)
    ap.add_argument("--centre", type=int, nargs=3, required=True, help="the patch's centre, grid voxels")
    ap.add_argument("--boxes", default="box,large")
    a = ap.parse_args()
    labels, e1, e2, e3, noise = a.labels, a.echo1, a.echo2, a.echo3, a.noise
    inputs, out, figs = a.inputs, a.out, a.figs
    centre = (a.centre[0], a.centre[1], a.centre[2])
    inputs.mkdir(parents=True, exist_ok=True)
    noise_copy = inputs / noise.name
    shutil.copyfile(noise, noise_copy)
    read_noise(noise_copy)  # it reads as orient-noise/1
    for name in a.boxes.split(","):
        run = L.Run(out / name, dict(HalfWidthVoxels=L.HALF[name], Centre=list(centre),
                                     PatchPathMM=L.PATCH_MM, SpeckVoxels=L.SPECK_VOXELS))
        lo, hi = L.box_bounds(L.HALF[name], centre)
        box = C.voxel_box(lo, hi, L.GRID_SHAPE)
        cr = C.crop(box, labels, echoes=[e1, e2, e3])
        written = C.write_crop(cr, out / name, overview=False)
        run.count(BoxLo=lo, BoxHi=hi, BoxShape=list(box.shape), BoxVoxels=int(np.prod(box.shape)))
        b = L.load_box(out / name, verify=True, centre=centre)
        cut = {f"{'ijk'[d]}{'-+'[s]}": [abs(edge[d] - (s == 1) - centre[d]), L.HALF[name]]
               for d in range(3) for s, edge in enumerate((lo, hi))
               if abs(edge[d] - (s == 1) - centre[d]) < L.HALF[name]}
        run.count(FacesCutByGrid=cut)
        labs = {int(v): int(n) for v, n in zip(*np.unique(b.dseg, return_counts=True))}
        run.count(Labels=labs, **b.specks)
        patch, arrival = patch_of(b)
        b.save(out / name / "patch.nii.gz", patch, np.uint8)
        b.save(out / name / "patch_path_mm.nii.gz", np.where(np.isfinite(arrival), arrival, np.nan))
        vol = float(np.prod(b.vox))
        run.count(PatchVoxels=int(patch.sum()), PatchVolumeMM3=round(patch.sum() * vol, 2),
                  CortexVoxelsInBox=int(b.cortex.sum()),
                  PatchVoxelsWithin2mmOfFace=int((patch & ~b.face_ok()).sum()),
                  NoiseCopy=str(noise_copy), Written={k: str(v) for k, v in written.items()})
        if name == "box":
            planes_figure(b, patch, figs / "patch-planes.png")
        run.done()
        print(name, run.rec["Counts"]["PatchVoxels"], "patch voxels", run.rec["Counts"]["PatchVolumeMM3"], "mm3", labs, b.specks)


if __name__ == "__main__":
    main()
