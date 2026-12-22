"""Work item 1 of docs/plans/patch-outside-in.md: the first look
(scratch/outside-in/patch.py of 2026-12-17) on the crop, with the patch in
place of its ball. No label edits are read.

    patch_first_look.py BOX_DIR FIG_DIR

BOX_DIR: a crop set with patch.nii.gz (patch_crop.py). Writes the figures
patch-<i>-<j>-<k>-{planes,slices,depth}.png into FIG_DIR and first_look.json
into BOX_DIR.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

import patch_lib as PL

BOX, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
B = PL.load_box(BOX)
C = np.asarray(B.centre_grid)
lo = B.lo
c = B.centre
vox = B.vox
h = float(vox.mean())
VIEW_MM = 10.0
tag = f"patch-{C[0]}-{C[1]}-{C[2]}"
seg = B.dseg
E = [B.echoes[q] for q in range(3)]
cortex = B.cortex
wm = B.wm
out = ~B.tissue
other = ~(cortex | wm | out)
patch = PL.patch_mask(B)
REC = {}
print("box", lo.tolist(), "labels in it:", {int(v): int(n) for v, n in zip(*np.unique(seg, return_counts=True))})
d_wm = ndi.distance_transform_edt(~wm, sampling=vox).astype(np.float32)
d_out = ndi.distance_transform_edt(~out, sampling=vox).astype(np.float32)
T = d_wm + d_out - h
g = np.sqrt(sum(np.gradient(d_wm, float(vox[a]), axis=a) ** 2 for a in range(3)))
ridge = cortex & (g < 0.75) & (d_wm > 0.48)
# relative depth from the outer surface: 0 at the outside, 1 at the WM (by distance)
rho = np.where(cortex, (d_out - h / 2) / np.maximum(T, 1e-6), np.nan)
print(f"patch: {int(patch.sum())} cortex voxels, {patch.sum() * vox.prod():.0f} mm3")
REC["PatchVoxels"] = int(patch.sum())
REC["T_patch_pct_5_25_50_75_95"] = np.percentile(T[patch], [5, 25, 50, 75, 95]).round(3).tolist()
REC["RidgeVoxelsInPatch"] = int((ridge & patch).sum())
REC["RidgeVoxelsInPatchFartherThan2mmFromOutside"] = int((ridge & patch & (d_out > 2)).sum())
REC["OtherLabelsInPatch"] = {int(v): int(n) for v, n in zip(*np.unique(seg[other & patch], return_counts=True))}
REC["T_cortex_box_median"] = float(np.median(T[cortex]))
REC["CortexVoxelsWithTAbove4mm_box"] = int((cortex & (T > 4)).sum())
print("label at the centre voxel:", int(seg[tuple(c)]), " d_wm", float(d_wm[tuple(c)]), " d_out", float(d_out[tuple(c)]))
print("T in the patch, mm, pct 5/25/50/75/95:", np.percentile(T[patch], [5, 25, 50, 75, 95]).round(2).tolist())
print("ridge voxels in the patch:", int((ridge & patch).sum()),
      "; farther than 2 mm from the outside:", int((ridge & patch & (d_out > 2)).sum()))
print("other labels (not cortex, WM, outside) in the patch:", REC["OtherLabelsInPatch"])

names = "ijk"
v = np.ceil(VIEW_MM / vox).astype(int)


def cut(a: np.ndarray, ax: int, s: int) -> np.ndarray:
    """The slice s of axis ax, cropped to the view, as (first other axis, second)."""
    sl = [slice(max(0, c[d] - v[d]), c[d] + v[d] + 1) for d in range(3)]
    sl[ax] = s
    return a[tuple(sl)]


def extent(ax: int) -> list[float]:
    o = [d for d in range(3) if d != ax]
    e = []
    for d in o:
        a0 = max(0, c[d] - v[d])
        e += [lo[d] + a0 - 0.5, lo[d] + min(seg.shape[d], c[d] + v[d] + 1) - 0.5]
    return e


def frame(p, ax: int, s: int, title: str) -> None:
    o = [d for d in range(3) if d != ax]
    mm = cut(patch, ax, s)
    if mm.any():
        e = extent(ax)
        X = np.arange(e[0] + 0.5, e[1])
        Y = np.arange(e[2] + 0.5, e[3])
        p.contour(X, Y, mm.T.astype(float), [0.5], colors="yellow", linewidths=0.8, linestyles="--")
    p.set_title(title, fontsize=9)
    p.set_xlabel(names[o[0]], fontsize=8)
    p.set_ylabel(names[o[1]], fontsize=8)
    p.tick_params(labelsize=7)


def lines(p, ax: int, s: int) -> None:
    e = extent(ax)
    X = np.arange(e[0] + 0.5, e[1])
    Y = np.arange(e[2] + 0.5, e[3])
    for m, col in ((wm, "orange"), (out, "cyan"), (other, "red")):
        mm = cut(m, ax, s)
        if mm.any() and not mm.all():
            p.contour(X, Y, mm.T.astype(float), [0.5], colors=col, linewidths=0.8)


WIN = [(60, 900), (60, 800), (60, 700)]
# figure 1: the three planes through the centre: the echoes plain, then with the labels' edges
fig, axs = plt.subplots(3, 5, figsize=(30, 18))
for ax in range(3):
    s = int(c[ax])
    e = extent(ax)
    for q in range(3):
        p = axs[ax, q]
        p.imshow(cut(E[q], ax, s).T, cmap="gray", origin="lower", extent=e, vmin=WIN[q][0],
                 vmax=np.percentile(cut(E[q], ax, s), 99.5), interpolation="nearest")
        frame(p, ax, s, f"echo {q + 1}, {names[ax]} = {C[ax]}")
    p = axs[ax, 3]
    p.imshow(cut(E[1], ax, s).T, cmap="gray", origin="lower", extent=e, vmin=60,
             vmax=np.percentile(cut(E[1], ax, s), 99.5), interpolation="nearest")
    lines(p, ax, s)
    rr = np.where(cut(ridge, ax, s), 1.0, np.nan)
    p.imshow(rr.T, cmap="spring", origin="lower", extent=e, vmin=0, vmax=1, interpolation="nearest")
    frame(p, ax, s, "echo 2: WM edge orange, outside edge cyan, other labels red, ridge magenta")
    p = axs[ax, 4]
    t = np.where(cut(cortex, ax, s), cut(T, ax, s), np.nan)
    p.imshow(cut(E[1], ax, s).T, cmap="gray", origin="lower", extent=e, vmin=60,
             vmax=np.percentile(cut(E[1], ax, s), 99.5), interpolation="nearest")
    q_ = p.imshow(t.T, cmap="turbo", origin="lower", extent=e, vmin=1.5, vmax=6, alpha=0.6, interpolation="nearest")
    plt.colorbar(q_, ax=p, shrink=0.7)
    frame(p, ax, s, "T = distance to outside + distance to WM (mm)")
fig.suptitle(f"voxel {C.tolist()}: 2 cm views, the patch (5 mm of path in the cortex label) dashed yellow, no label edits", fontsize=12)
plt.tight_layout()
plt.savefig(OUT / f"{tag}-planes.png", dpi=75)
plt.close()

# figure 2: slices through the patch along each axis (echo 2 with the edges), every 1.5 mm
offs = np.arange(-4.5, 4.6, 1.5)
fig, axs = plt.subplots(3, len(offs), figsize=(4.2 * len(offs), 13))
for ax in range(3):
    for p, o_ in zip(axs[ax], offs):
        s = int(np.clip(c[ax] + round(o_ / vox[ax]), 0, seg.shape[ax] - 1))
        e = extent(ax)
        p.imshow(cut(E[1], ax, s).T, cmap="gray", origin="lower", extent=e, vmin=60,
                 vmax=np.percentile(cut(E[1], ax, s), 99.5), interpolation="nearest")
        lines(p, ax, s)
        rr = np.where(cut(ridge, ax, s), 1.0, np.nan)
        p.imshow(rr.T, cmap="spring", origin="lower", extent=e, vmin=0, vmax=1, interpolation="nearest")
        frame(p, ax, s, f"{names[ax]} = {s + lo[ax]}")
fig.suptitle("echo 2 through the patch: WM edge orange, outside edge cyan, other labels red, ridge magenta", fontsize=12)
plt.tight_layout()
plt.savefig(OUT / f"{tag}-slices.png", dpi=70)
plt.close()

# figure 3: depth from the outer surface, and the echoes against it in the patch
fig, axs = plt.subplots(2, 4, figsize=(26, 12))
for ax in range(3):
    s = int(c[ax])
    e = extent(ax)
    p = axs[0, ax]
    p.imshow(cut(E[1], ax, s).T, cmap="gray", origin="lower", extent=e, vmin=60,
             vmax=np.percentile(cut(E[1], ax, s), 99.5), interpolation="nearest")
    X = np.arange(e[0] + 0.5, e[1])
    Y = np.arange(e[2] + 0.5, e[3])
    rr = cut(rho, ax, s)
    p.contour(X, Y, np.nan_to_num(rr, nan=-1).T, np.arange(0.1, 1.0, 0.2), cmap="turbo", linewidths=0.7)
    frame(p, ax, s, f"relative depth by distance, levels 0.1 to 0.9, {names[ax]} = {C[ax]}")
ok = patch & ~ridge
rp = rho[ok]
bins = np.linspace(0, 1, 26)
mid = (bins[:-1] + bins[1:]) / 2
p = axs[0, 3]
p.hist(T[patch], bins=40, color="0.4")
p.set_xlabel("T (mm)")
p.set_title("T over the patch's cortex voxels")
k = np.digitize(rp, bins) - 1
for q in range(3):
    p = axs[1, q]
    val = E[q][ok]
    H, _, ye = np.histogram2d(rp, val, bins=[bins, np.linspace(*np.percentile(val, [0.5, 99.5]), 80)])
    H /= np.maximum(H.sum(axis=1, keepdims=True), 1)
    p.imshow(H.T, origin="lower", aspect="auto", extent=[0, 1, ye[0], ye[-1]], cmap="magma")
    med = [np.median(val[k == j]) if (k == j).sum() > 20 else np.nan for j in range(len(mid))]
    p.plot(mid, med, "c-", lw=1.5)
    p.set_xlabel("relative depth (0 outside, 1 WM)")
    p.set_ylabel(f"echo {q + 1}")
    p.set_title(f"echo {q + 1} against depth, all the patch (median cyan)")
    print(f"echo {q + 1} median by depth:", np.round(med, 0).tolist())
    REC[f"Echo{q + 1}MedianByRelativeDepth"] = np.round(med, 1).tolist()
p = axs[1, 3]
for q in range(3):
    val = E[q][ok]
    med = np.array([np.median(val[k == j]) if (k == j).sum() > 20 else np.nan for j in range(len(mid))])
    p.plot(mid, med / np.nanmean(med), label=f"echo {q + 1}")
p.set_xlabel("relative depth (0 outside, 1 WM)")
p.set_ylabel("median / its mean")
p.legend()
p.set_title("the three medians, each over its mean")
plt.tight_layout()
plt.savefig(OUT / f"{tag}-depth.png", dpi=70)
plt.close()
REC["RelativeDepthBins"] = mid.round(3).tolist()
(BOX / "first_look.json").write_text(json.dumps(REC, indent=1))
print("done")
