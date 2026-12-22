"""Work item 4 of docs/plans/patch-outside-in.md, step J2: one figure with
the sections of echo 3 of several fields side by side, on one section line.

    patch_d3_sections6.py OUT_PNG LABEL=COLUMNS_NPZ [LABEL=...] [--v V]

Each COLUMNS_NPZ is item 3's columns of a field (patch_columns.py, default
rules): raw echo 3 (unfold[..., 2]) on its own u_coord, the section along u
at flat-map v = V (default 0, the nearest grid row), as in progress
laminar_wm.py; the WM-label entry dotted orange. One grey range for all
panels: the 0.5 and 99.5 percentiles of echo 3 over all the fields' samples
with coordinate > 0.3 (laminar_wm.py's rule, pooled).
"""

from __future__ import annotations

import sys

import numpy as np


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--v")]
    v0 = 0.0
    for a in sys.argv[1:]:
        if a.startswith("--v="):
            v0 = float(a.split("=", 1)[1])
    if len(args) < 2:
        sys.exit(__doc__)
    out, specs = args[0], [a.split("=", 1) for a in args[1:]]
    data = []
    pool = []
    for lab, p in specs:
        d = np.load(p, allow_pickle=True)
        U, z, gc, gu, gv, wm = d["unfold"], d["u_coord"], d["grid_col"], d["grid_u"], d["grid_v"], d["depth_wm"]
        ok = gc >= 0
        V = np.full(gc.shape + (len(z),), np.nan, np.float32)
        V[ok] = U[gc[ok], :, 2]
        W = np.full(gc.shape, np.nan)
        W[ok] = wm[gc[ok]]
        j = int(np.argmin(abs(gv - v0)))
        data.append((lab, V[:, j, :].T, gu, z, W[:, j]))
        pool.append(V[:, :, z > 0.3].ravel())
    allv = np.concatenate(pool)
    lo, hi = np.nanpercentile(allv, [0.5, 99.5])
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, len(data), figsize=(4.2 * len(data), 5), constrained_layout=True, squeeze=False)
    for k, (lab, img, xs, z, w) in enumerate(data):
        ax[0, k].imshow(img, cmap="gray", vmin=lo, vmax=hi, aspect="auto", extent=(xs[0], xs[-1], z[-1], z[0]))
        ax[0, k].plot(xs, w, ".", color="orange", ms=2)
        ax[0, k].set_ylim(z[-1], 0)
        unit = "depth (mm)" if lab == "D0" else "−τ (a.u.)"
        ax[0, k].set_title(f"{lab}: echo 3, section along u at v = {v0:g} mm", fontsize=8)
        ax[0, k].set_ylabel(unit, fontsize=7)
    fig.suptitle(f"raw echo 3, one grey range [{lo:.4g}, {hi:.4g}] for all panels; orange = entry into the WM label",
                 fontsize=9)
    fig.savefig(out, dpi=70)
    print("done", lo, hi)


if __name__ == "__main__":
    main()
