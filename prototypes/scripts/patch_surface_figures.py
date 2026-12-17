"""Work item 2 of docs/plans/patch-outside-in.md: the progress figures of the
surface candidates drawn again from their fields (no rerun), patch-zoomed
(patch_surface_lib.outline_figure).

    patch_surface_figures.py BOX_DIR ITEM2_BOX_DIR FIG_DIR

FIG_DIR/<candidate>-<box>.png for every candidate of ITEM2_BOX_DIR: S0 alone;
any other with S0; S1 also over echo 1 only, as its run drew it; the c
variants with their source.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import patch_lib as PL
import patch_surface_lib as SL


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("box_dir", type=Path)
    ap.add_argument("item2_box_dir", type=Path)
    ap.add_argument("fig_dir", type=Path)
    a = ap.parse_args()
    boxname = Path(a.box_dir).resolve().name
    box = PL.load_box(a.box_dir)
    phi0 = SL.read_field(a.item2_box_dir / "S0")
    for name in SL.STEPS:
        if not (a.item2_box_dir / name / SL.FIELD).exists():
            print(f"{name}: missing", flush=True)
            continue
        fields = {"S0": phi0}
        src = {"S2c": "S2", "S3c-echoes23": "S3-echoes23", "S3c-echoes123": "S3-echoes123"}.get(name)
        if src and (a.item2_box_dir / src / SL.FIELD).exists():
            fields[src] = SL.read_field(a.item2_box_dir / src)
        fields[name] = SL.read_field(a.item2_box_dir / name)
        p = SL.outline_figure(box, fields, a.fig_dir / f"{name}-{boxname}.png", echo=0,
                              title=f"{' and '.join(reversed(fields))} (φ = 0), box {boxname}")
        print(p, flush=True)


if __name__ == "__main__":
    main()
