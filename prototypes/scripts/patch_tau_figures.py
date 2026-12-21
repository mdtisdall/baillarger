"""Work item 3 of docs/plans/patch-outside-in.md: the τ candidates' progress
figures drawn again from their fields (no rerun), patch-zoomed
(patch_tau_lib.level_figure).

    patch_tau_figures.py BOX_DIR SURFACE_DIR ITEM3_SURF_BOX_DIR FIG_DIR

ITEM3_SURF_BOX_DIR is item-3/<S>/<box>. For each candidate there that has a
field: D0, R1, R2 (one field each), D1 (r1 and r3 side by side), D2a, D2b,
D2c (each stage's solves side by side) and D2c-fromD1 (its last field) →
FIG_DIR/<name>-<box>.png. Levels: depth every 0.25 mm to 5 mm; R1 and R2 at
0.1 … 0.9, as their runs drew them.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import patch_lib as PL
import patch_tau_lib as TL

FRACTION_LEVELS = np.arange(0.1, 1.0, 0.1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("box_dir", type=Path)
    ap.add_argument("surface_dir", type=Path)
    ap.add_argument("item3", type=Path)
    ap.add_argument("fig_dir", type=Path)
    a = ap.parse_args()
    box = PL.load_box(a.box_dir)
    bname = Path(a.box_dir).resolve().name
    phi = TL.load_surface(a.surface_dir, box).phi
    figs: dict[str, tuple[dict[str, np.ndarray], np.ndarray | None]] = {}

    def load(p: Path) -> np.ndarray | None:
        return PL.load_nifti(p) if p.exists() else None

    for c in ("D0", "D2c-fromD1"):
        t = load(a.item3 / c / "tau.nii.gz")
        if t is not None:
            figs[c] = ({c: t}, None)
    for c in ("R1", "R2"):
        f = load(a.item3 / c / "fraction.nii.gz")
        if f is not None:
            figs[c] = ({c: f}, FRACTION_LEVELS)
    d1 = {c: t for c in ("D1-r1", "D1-r3") if (t := load(a.item3 / c / "tau.nii.gz")) is not None}
    if d1:
        figs["D1"] = (d1, None)
    for x in "abc":
        d = a.item3 / f"D2{x}"
        solves = sorted(d.glob(f"tau_stage-{x}_solve-*.nii.gz"))
        fields = {p.name.split("_")[-1].split(".")[0]: PL.load_nifti(p) for p in solves}
        if not fields and (t := load(d / "tau.nii.gz")) is not None:
            fields = {f"D2{x}": t}
        if fields:
            figs[f"D2{x}"] = ({f"D2{x} {k}": v for k, v in fields.items()}, None)
    for name, (fields, lv) in figs.items():
        what = ("levels 0.1 … 0.9" if lv is not None
                else f"τ level lines every 0.25 ({TL.tau_unit(name)})")
        p = TL.level_figure(box, fields, phi, a.fig_dir / f"{name}-{bname}.png", levels=lv,
                            title=f"{name} ({bname}, surface {a.surface_dir.name}): {what}, surface cyan, patch yellow")
        print(p, flush=True)


if __name__ == "__main__":
    main()
