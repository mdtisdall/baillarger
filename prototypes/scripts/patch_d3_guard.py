"""Work item 4 of docs/plans/patch-outside-in.md, step J3: the plan's guard,
the angle between ∇τ of a written D3 field and ∇τ of its start field.

    patch_d3_guard.py BOX_DIR OUT_DIR NAME=D3_DIR:START_DIR [NAME=...]

At the patch voxels (patch_lib.patch_mask) where both fields and their
central-difference gradients (numpy.gradient, voxel size from the box) are
finite and non-zero: the angle in degrees, median and p90 over all of them
and by the start's depth −τ_start in patch_d3_diag.BANDS (the start's own
units: mm for D0, arbitrary units for D2a-wO). Writes OUT_DIR/guard.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

import patch_lib as PL
import patch_tau_lib as TL
from patch_d3_diag import BANDS


def grad(t: np.ndarray, vox: Any) -> np.ndarray:
    return np.stack(np.gradient(t, *[float(v) for v in vox]), axis=-1)


def main() -> None:
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    box_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    box = PL.load_box(box_dir)
    patch = PL.patch_mask(box)
    res: dict[str, Any] = {}
    for spec in sys.argv[3:]:
        name, rest = spec.split("=", 1)
        d3, st = (Path(x) for x in rest.split(":"))
        t1 = TL.read_field(d3, TL.TAU).astype(np.float64)
        t0 = TL.read_field(st, TL.TAU).astype(np.float64)
        g1, g0 = grad(t1, box.vox)[patch], grad(t0, box.vox)[patch]
        n1, n0 = np.linalg.norm(g1, axis=1), np.linalg.norm(g0, axis=1)
        ok = np.isfinite(n1) & np.isfinite(n0) & (n1 > 0) & (n0 > 0)
        cosang = np.clip((g1[ok] * g0[ok]).sum(1) / (n1[ok] * n0[ok]), -1.0, 1.0)
        ang = np.degrees(np.arccos(cosang))
        dep = -t0[patch][ok]
        rec: dict[str, Any] = dict(PatchVoxels=int(patch.sum()), VoxelsWithAngle=int(ok.sum()),
                                   All=dict(p50=round(float(np.median(ang)), 2),
                                            p90=round(float(np.percentile(ang, 90)), 2)))
        for lo, hi in BANDS:
            m = (dep >= lo) & (dep < hi)
            rec[f"{lo:g}-{hi:g}"] = (dict(n=int(m.sum()), p50=round(float(np.median(ang[m])), 2),
                                          p90=round(float(np.percentile(ang[m], 90)), 2)) if m.sum() else dict(n=0))
        res[name] = rec
        print(name, rec["All"], flush=True)
    (out / "guard.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
