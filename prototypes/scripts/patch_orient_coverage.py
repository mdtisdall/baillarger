"""Item 3 follow-up: what the data normal has at and past the GM/WM edge, for
each mask of patch_tau_lib.data_normal.

    patch_orient_coverage.py BOX_DIR SURFACE_DIR NOISE OUT_ROOT OUT_JSON

BOX_DIR: a crop set of item 1. SURFACE_DIR: a surface of item 2. NOISE: the
orient noise file. OUT_ROOT: item-3/<S>/<box> (the caches are those of
patch_tau_d2.py: orient.npz and orient-dil<D>mm.npz in item-3/<box>/,
orient-wO.npz in OUT_ROOT; each is computed and written if it is missing).

Variants: the cortex label dilated 0.48 mm (the default), 1.2 mm ("-w12"),
and the tissue of Ω ("-wO", no label). Voxels: within 1.3 mm of the patch
(item-1 patch.nii.gz) with φ > 0, binned by the signed distance from the
WM-label face (patch_tau_lib.wm_face_distance, WM_FACE_BINS; the label only
bins). Per bin and variant: the voxels, the share with n̂ (c > 0), the median
c over those, and the share with c ≥ 0.3.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from scipy import ndimage as ndi

import patch_lib as PL
import patch_tau_d2 as D2
import patch_tau_lib as TL

NEAR_PATCH_MM = 1.3
VARIANTS = ((TL.DILATE_MM, False), (1.2, False), (TL.DILATE_MM, True))


def main(argv: list[str]) -> None:
    if len(argv) != 5:
        raise SystemExit(__doc__)
    box_dir, surf_dir, noise, out_root, out_json = (Path(a) for a in argv)
    box = PL.load_box(box_dir)
    surf = TL.load_surface(surf_dir, box)
    om, om_src = D2.omega_cached(surf, box, out_root)
    near = ndi.distance_transform_edt(~PL.patch_mask(box), sampling=box.vox) <= NEAR_PATCH_MM + 1e-6
    sel = near & (surf.phi > 0)
    d = TL.wm_face_distance(box)[sel]
    b = np.digitize(d, TL.WM_FACE_BINS[1:-1])
    labels = TL.wm_face_bin_labels()
    res: dict = {"Voxels": int(sel.sum()), "Omega": om_src, "Bins": labels,
                 "VoxelsPerBin": [int((b == i).sum()) for i in range(len(labels))], "Variants": {}}
    for dil, omega in VARIANTS:
        sx, _ = TL.orient_variant(dil, omega)
        cache = D2.orient_cache(out_root, box_dir.name, dil, omega)
        t0 = time.time()
        how = "read" if cache.exists() else "computed and written"
        n, c = TL.data_normal(box, noise, cache, dilate_mm=dil, mask=om.mask if omega else None)
        cs = c[sel].astype(np.float64)
        rows = []
        for i in range(len(labels)):
            m = b == i
            has = cs[m] > 0
            rows.append({"Bin": labels[i], "Voxels": int(m.sum()),
                         "ShareWithN": round(float(has.mean()), 4) if m.any() else None,
                         "MedianC": round(float(np.median(cs[m][has])), 4) if has.any() else None,
                         "ShareCAtLeast0.3": round(float((cs[m] >= 0.3).mean()), 4) if m.any() else None})
        res["Variants"][sx or "default"] = {"Mask": "tissue of Ω" if omega else f"cortex dilated {dil} mm",
                                            "Cache": str(cache), "How": how,
                                            "Seconds": round(time.time() - t0, 2), "Rows": rows}
        print(json.dumps({"variant": sx or "default", "how": how, "rows": rows}), flush=True)
    import resource

    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    res["PeakMemoryGB"] = round((r if sys.platform == "darwin" else r * 1024) / 2**30, 3)
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(out_json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
