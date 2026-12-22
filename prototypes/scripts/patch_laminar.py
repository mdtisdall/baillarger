"""Work item 5 of docs/plans/patch-outside-in.md: the laminar images of one τ
candidate's columns, in the form used for items 3 and 4 (the scratch script
laminar_wm_edge.py, unchanged in what it draws).

    patch_laminar.py COLUMNS_NPZ OUT_PNG TITLE [EDGE_NPZ]

COLUMNS_NPZ: patch_columns.py's columns of the candidate (its directory's
name is the candidate's: only D0's coordinate is a depth in mm, every other
τ is in arbitrary units). Grey = the raw echo (echoes 2 and 3).
- En face, at the coordinates DEPTHS: the unfolded volume on the flat grid,
  each image scaled by its own 2 and 99.5 percentiles.
- Sections along u at v = −2.5, 0, 2.5 mm and along v at u = −2.5, 0, 2.5
  mm: one grey range per echo, the 0.5 and 99.5 percentiles of that echo
  over the candidate's samples with coordinate > 0.3. Orange dots: the
  entry into the WM label. With EDGE_NPZ (the per-column contrast edge,
  edge_depth: patch_tau_measures.py's measures/edges/<letter>_<box>.npz or
  patch_d4_measures.py's OUT_DIR/edges/<cand>.npz), cyan dots: the contrast edge.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

DEPTHS = (0.5, 1.0, 1.5, 2.0, 2.5, 2.75, 3.0, 3.25, 3.5, 4.0)
SECTIONS = (-2.5, 0.0, 2.5)


def main(argv: list[str]) -> None:
    if len(argv) < 3:
        raise SystemExit(__doc__)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = np.load(argv[0], allow_pickle=True)
    cand = Path(argv[0]).resolve().parent.parent.name
    zname, zunit = ("depth", "mm") if cand == "D0" else ("-tau", "a.u.")
    U, z, gc, gu, gv, wm = d["unfold"], d["u_coord"], d["grid_col"], d["grid_u"], d["grid_v"], d["depth_wm"]
    ok = gc >= 0
    edge = np.load(argv[3])["edge_depth"] if len(argv) > 3 else None

    def vol(e: int) -> np.ndarray:
        V = np.full(gc.shape + (len(z),), np.nan, np.float32)
        V[ok] = U[gc[ok], :, e]
        return V

    fig = plt.figure(figsize=(24, 20))
    ext = (gu[0], gu[-1], gv[0], gv[-1])
    for r, e in enumerate((1, 2)):
        V = vol(e)
        lo, hi = np.nanpercentile(V[:, :, z > 0.3], [0.5, 99.5])
        for c, dp in enumerate(DEPTHS):
            ax = fig.add_subplot(6, 10, r * 10 + c + 1)
            k = int(np.argmin(abs(z - dp)))
            a, b = np.nanpercentile(V[:, :, k], [2, 99.5])
            ax.imshow(V[:, :, k].T, origin="lower", cmap="gray", vmin=a, vmax=b, extent=ext)
            ax.set_title(f"echo {e + 1}, {zname} {dp} ({zunit})", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
        W = np.full(gc.shape, np.nan)
        W[ok] = wm[gc[ok]]
        G = np.full(gc.shape, np.nan)
        if edge is not None:
            G[ok] = edge[gc[ok]]
        for s, name in enumerate(("v", "u")):
            for c, x0 in enumerate(SECTIONS):
                ax = fig.add_subplot(6, 3, 6 + (r * 2 + s) * 3 + c + 1)
                if name == "v":
                    j = int(np.argmin(abs(gv - x0)))
                    img, xs, w, g = V[:, j, :].T, gu, W[:, j], G[:, j]
                    lab = f"section along u at v = {x0} mm"
                else:
                    i = int(np.argmin(abs(gu - x0)))
                    img, xs, w, g = V[i, :, :].T, gv, W[i, :], G[i, :]
                    lab = f"section along v at u = {x0} mm"
                ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, aspect="auto", extent=(xs[0], xs[-1], z[-1], z[0]))
                ax.plot(xs, w, ".", color="orange", ms=2)
                if edge is not None:
                    ax.plot(xs, g, ".", color="cyan", ms=2)
                ax.set_ylim(z[-1], 0)
                ax.set_title(f"echo {e + 1}: {lab}", fontsize=8)
                ax.set_ylabel(f"{zname} ({zunit})", fontsize=7)
    fig.suptitle(argv[2] + "  (grey = raw echo; en-face images scaled per depth; orange = entry into the WM label"
                 + ("; cyan = contrast edge)" if edge is not None else ")"), fontsize=11)
    fig.subplots_adjust(left=0.03, right=0.99, top=0.95, bottom=0.03, hspace=0.3, wspace=0.12)
    fig.savefig(argv[1], dpi=70)


if __name__ == "__main__":
    main(sys.argv[1:])
