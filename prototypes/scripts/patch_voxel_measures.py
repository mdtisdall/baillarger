"""Work item 7 of docs/plans/patch-outside-in.md: the measures per voxel
("Measures per voxel"), for a list of τ fields of one patch.

    patch_voxel_measures.py BOX_DIR LEVEL_NPZ DEPTH_TAU_DIR OUT_DIR
        --field NAME TAU_DIR COLUMNS_NPZ EDGES_NPZ [--field ...]

BOX_DIR: a crop set of item 1 (patch_lib.load_box; patch.nii.gz beside it).
LEVEL_NPZ: patch_columns.py's level cache (orient.local_level, "level",
(3, *box)) of that box: the trend. DEPTH_TAU_DIR: the τ field whose depth
(−τ) bins the ball centres for the tables "by depth" (D0: distance from the
outer surface), the same for every field. For each field: TAU_DIR holds
tau.nii.gz; COLUMNS_NPZ is patch_columns.py's columns of that field (item
3's rules) and EDGES_NPZ patch_tau_measures.py's per-column contrast edge on
those columns (measures/edges/<letter>_<box>.npz; its limit_depth is the
field's coordinate at the edge + 0.5 mm of path).

Writes OUT_DIR/voxel_measures.json, OUT_DIR/voxel_measures.md (tables),
OUT_DIR/<NAME>.npz (the ball centres and their values), figures in
OUT_DIR/figures/, and OUT_DIR/run.json.

Readings (literal; also in run.json):
- The voxels of a field: the voxels where its τ is finite (Ω), within
  PATCH_DILATE_MM (EDT, mm) of the patch mask, and with −τ ≤ L(v). L(v) is
  the field's limit_depth (its coordinate at its contrast edge + 0.5 mm of
  path) of the column whose path passes nearest the voxel in 3D (KD-tree over
  every path sample of the columns that have a finite limit). The columns
  only carry the edge's coordinate to the voxels; nothing is counted along
  them, and each voxel is counted once. The patch mask holds the cortex label
  only, so it is dilated to take in the tissue past the label face down to
  the limit; the dilation also adds up to PATCH_DILATE_MM at the patch's
  lateral border.
- Signals: per echo, raw (the echo's value) and with the trend removed (log
  echo − the level; NaN outside the level's mask, the cortex label dilated
  0.48 mm, so n is given per signal).
- Bins: of −τ, BIN wide, from the smallest −τ of the field's voxels (a field
  whose top is not at τ = 0 has bins from its own top).
- Explained variance: 1 − W / V, V the variance of the voxels' values, W
  the plain mean over the bins with ≥ 2 voxels of the within-bin variance
  (EV, the literal reading of item 3) and the pooled within-bin variance
  (EVp, count-weighted). Whole patch: both. Balls: EV, and only where the
  ball has ≥ MIN_BALL_VOXELS voxels with a finite value and ≥ 2 bins with
  ≥ 2 voxels.
- Ball centres: the points of a lattice of LATTICE_MM (in mm, along the box
  axes, through the centre voxel of the box) whose nearest voxel is one of
  the field's voxels. Ball: the field's voxels whose centres are within the
  radius of the centre (mm). Radii RADII_MM.
- Reported per field, echo and signal: the median over the centres per
  radius; the same by the centre's depth (−τ of DEPTH_TAU_DIR at the
  centre's nearest voxel, bins DEPTH_BINS_MM); maps in the three planes
  through the centre voxel (the lattice points on each plane).
No ranking and no conclusions are made here.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import patch_lib as PL
import patch_tau_lib as TL
from baillarger import orient as O

PATCH_DILATE_MM = 1.0
BIN = 0.08
LATTICE_MM = 0.5
RADII_MM = (0.5, 1.0, 2.0)
MIN_BALL_VOXELS = 20
DEPTH_BINS_MM = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0)
SIGNALS = ("raw", "dt")


def r4(x: Any) -> Any:
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def explained(x: np.ndarray, b: np.ndarray) -> tuple[float, float, int]:
    """(EV, EVp, n) of the values x over the bins b (ints ≥ 0)."""
    ok = np.isfinite(x)
    x, b = x[ok], b[ok]
    n = int(x.size)
    if n < 3:
        return np.nan, np.nan, n
    V = float(x.var())
    if V <= 0:
        return np.nan, np.nan, n
    nb = int(b.max()) + 1
    cnt = np.bincount(b, minlength=nb).astype(float)
    s1 = np.bincount(b, x, minlength=nb)
    s2 = np.bincount(b, x * x, minlength=nb)
    use = cnt >= 2
    if use.sum() < 2:
        return np.nan, np.nan, n
    var = s2[use] / cnt[use] - (s1[use] / cnt[use]) ** 2
    return 1 - float(var.mean()) / V, 1 - float((var * cnt[use]).sum() / cnt[use].sum()) / V, n


def field_voxels(tau: np.ndarray, patch_near: np.ndarray, cols: Path, edges: Path, box: PL.PatchBox
                 ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """The field's voxels (mask) and L(v) on them; counts."""
    z = np.load(cols)
    path = np.asarray(z["path"], np.float64)              # (nc, ns, 3) box voxels
    lim = np.asarray(np.load(edges)["limit_depth"], np.float64)
    if len(lim) != path.shape[0]:
        raise SystemExit(f"{edges}: {len(lim)} columns, {cols}: {path.shape[0]}")
    has = np.isfinite(lim)
    P = path[has]
    L = np.broadcast_to(lim[has][:, None], P.shape[:2])
    ok = np.isfinite(P).all(-1)
    pts = P[ok] * box.vox
    lv = L[ok]
    cand = np.isfinite(tau) & patch_near
    ijk = np.argwhere(cand)
    d, j = cKDTree(pts).query(ijk * box.vox)
    Lv = lv[j]
    keep = -tau[tuple(ijk.T)] <= Lv
    mask = np.zeros(tau.shape, bool)
    mask[tuple(ijk[keep].T)] = True
    Lg = np.full(tau.shape, np.nan)
    Lg[tuple(ijk[keep].T)] = Lv[keep]
    info = dict(ColumnsWithLimit=int(has.sum()), Columns=int(len(lim)),
                CandidateVoxels=int(len(ijk)), Voxels=int(keep.sum()),
                VolumeMM3=round(float(keep.sum() * np.prod(box.vox)), 2),
                DistanceToNearestPathSampleMM_p50_p95_max=[r4(v) for v in np.percentile(d[keep], [50, 95, 100])],
                LimitDepth_p5_p50_p95=[r4(v) for v in np.percentile(lim[has], [5, 50, 95])])
    return mask, Lg, info


def lattice(mask: np.ndarray, box: PL.PatchBox) -> np.ndarray:
    """(m, 3) lattice points (box voxel coordinates, float) whose nearest
    voxel is in mask; the lattice passes through the box's centre voxel."""
    c = np.asarray(box.centre_grid) - box.lo
    step = LATTICE_MM / box.vox
    axes = []
    for a in range(3):
        k0 = int(np.floor(c[a] / step[a]))
        k1 = int(np.floor((mask.shape[a] - 1 - c[a]) / step[a]))
        axes.append(c[a] + np.arange(-k0, k1 + 1) * step[a])
    G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    n = np.rint(G).astype(np.int64)
    inb = (n >= 0).all(1) & (n < np.array(mask.shape)).all(1)
    G, n = G[inb], n[inb]
    return G[mask[tuple(n.T)]]


def main(argv: list[str]) -> None:
    if len(argv) < 4 or "--field" not in argv:
        raise SystemExit(__doc__)
    k = argv.index("--field")
    box_dir, level_npz, depth_dir, out = (Path(a) for a in argv[:4])
    rest = argv[k:]
    fields = []
    while rest:
        if rest[0] != "--field" or len(rest) < 5:
            raise SystemExit(__doc__)
        fields.append((rest[1], Path(rest[2]), Path(rest[3]), Path(rest[4])))
        rest = rest[5:]
    run = PL.Run(out, dict(PatchDilateMM=PATCH_DILATE_MM, Bin=BIN, LatticeMM=LATTICE_MM, RadiiMM=RADII_MM,
                           MinBallVoxels=MIN_BALL_VOXELS, DepthBinsMM=DEPTH_BINS_MM,
                           Fields={f[0]: [str(x) for x in f[1:]] for f in fields}))
    box = PL.load_box(box_dir)
    patch = PL.patch_mask(box)
    near = ndi.distance_transform_edt(~patch, sampling=box.vox) <= PATCH_DILATE_MM + 1e-9
    level = np.asarray(np.load(level_npz)["level"], np.float64)
    if level.shape[1:] != box.shape:
        raise SystemExit("level cache does not match the box")
    echoes = box.echoes.astype(np.float64)
    sig = {"raw": echoes, "dt": O.log_echo(echoes) - level}
    depth_ref = -TL.read_field(depth_dir).astype(np.float64)
    res: dict[str, Any] = {}
    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    for name, tdir, cols, edges in fields:
        t0 = time.time()
        tau = TL.read_field(tdir).astype(np.float64)
        mask, Lg, info = field_voxels(tau, near, cols, edges, box)
        ijk = np.argwhere(mask)
        u = -tau[tuple(ijk.T)]
        b = np.floor((u - u.min()) / BIN + 1e-9).astype(np.int64)
        vals = {(s, e): sig[s][e][tuple(ijk.T)] for s in SIGNALS for e in range(3)}
        whole = {}
        for (s, e), x in vals.items():
            ev, evp, n = explained(x, b)
            whole[f"{s}_echo{e + 1}"] = dict(EV=r4(ev), EVp=r4(evp), n=n)
        C = lattice(mask, box)
        tree = cKDTree(ijk * box.vox)
        cdepth = depth_ref[tuple(np.rint(C).astype(np.int64).T)]
        balls = np.full((len(RADII_MM), len(C), len(SIGNALS), 3), np.nan)
        nvox = np.zeros((len(RADII_MM), len(C)), np.int64)
        for ri, rad in enumerate(RADII_MM):
            lists = tree.query_ball_point(C * box.vox, rad)
            for ci, li in enumerate(lists):
                li = np.asarray(li, np.int64)
                nvox[ri, ci] = li.size
                if li.size < MIN_BALL_VOXELS:
                    continue
                bb = b[li] - b[li].min()
                for si, s in enumerate(SIGNALS):
                    for e in range(3):
                        x = vals[(s, e)][li]
                        if np.isfinite(x).sum() < MIN_BALL_VOXELS:
                            continue
                        balls[ri, ci, si, e] = explained(x, bb)[0]
        ball_rec: dict[str, Any] = {}
        for ri, rad in enumerate(RADII_MM):
            for si, s in enumerate(SIGNALS):
                for e in range(3):
                    v = balls[ri, :, si, e]
                    byd = {}
                    for d0, d1 in zip(DEPTH_BINS_MM[:-1], DEPTH_BINS_MM[1:], strict=True):
                        m = (cdepth >= d0) & (cdepth < d1) & np.isfinite(v)
                        byd[f"{d0:g}-{d1:g}"] = dict(median=r4(np.median(v[m])) if m.any() else None, n=int(m.sum()))
                    fin = np.isfinite(v)
                    ball_rec[f"r{rad:g}_{s}_echo{e + 1}"] = dict(
                        median=r4(np.median(v[fin])) if fin.any() else None,
                        p25_p75=[r4(q) for q in np.percentile(v[fin], [25, 75])] if fin.any() else None,
                        centres=int(fin.sum()), by_depth=byd)
        np.savez_compressed(out / f"{name}.npz", centres=C.astype(np.float32), centre_depth=cdepth,
                            ev=balls.astype(np.float32), nvox=nvox, radii=np.array(RADII_MM),
                            signals=np.array(SIGNALS), mask=mask, limit=Lg.astype(np.float32))
        res[name] = dict(Voxels=info, Whole=whole, Centres=int(len(C)),
                         BallVoxels_median={f"r{rad:g}": int(np.median(nvox[ri])) for ri, rad in enumerate(RADII_MM)},
                         Balls=ball_rec, Seconds=round(time.time() - t0, 1))
        print(f"{name}: {info['Voxels']} voxels, {len(C)} centres, {time.time() - t0:.1f} s", flush=True)
        maps(name, box, C, balls, mask, figdir)
    (out / "voxel_measures.json").write_text(json.dumps(res, indent=1, default=PL._json))
    (out / "voxel_measures.md").write_text(markdown(res))
    summary_figure(res, figdir / "summary.png")
    run.count(**{n: res[n]["Voxels"] for n in res})
    run.done()


def maps(name: str, box: PL.PatchBox, C: np.ndarray, balls: np.ndarray, mask: np.ndarray, figdir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = np.asarray(box.centre_grid) - box.lo
    planes = [(a, int(c[a])) for a in range(3)]
    bg = box.echoes[1].astype(np.float64)
    lo, hi = np.percentile(bg[mask], [1, 99])
    for e in range(3):
        fig, axs = plt.subplots(len(RADII_MM) * 2, 3, figsize=(13, 4.0 * len(RADII_MM) * 2), squeeze=False)
        for ri, rad in enumerate(RADII_MM):
            for si, s in enumerate(SIGNALS):
                row = ri * 2 + si
                for pi, (a, idx) in enumerate(planes):
                    ax = axs[row, pi]
                    sl = [slice(None)] * 3
                    sl[a] = idx  # type: ignore[call-overload]
                    img = bg[tuple(sl)]
                    ax.imshow(img.T, origin="lower", cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
                    ax.contour(mask[tuple(sl)].T.astype(float), [0.5], colors="y", linewidths=0.6)
                    on = np.abs(C[:, a] - c[a]) < 1e-6
                    oth = [x for x in range(3) if x != a]
                    sc = ax.scatter(C[on, oth[0]], C[on, oth[1]], c=balls[ri, on, si, e], s=14, marker="s",
                                    cmap="viridis", vmin=0, vmax=1)
                    ax.set_title(f"r {rad:g} mm, {s}, plane axis {a} = {idx}", fontsize=8)
                    ax.set_xticks([])
                    ax.set_yticks([])
                plt.colorbar(sc, ax=axs[row, -1], fraction=0.04)
        fig.suptitle(f"{name}: explained variance by τ within a ball, echo {e + 1} (yellow: the field's voxels)",
                     fontsize=10)
        plt.tight_layout()
        plt.savefig(figdir / f"map-{name}-echo{e + 1}.png", dpi=60)
        plt.close()


def summary_figure(res: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(2, 3, figsize=(14, 7.5), squeeze=False)
    for si, s in enumerate(SIGNALS):
        for e in range(3):
            ax = axs[si, e]
            for name, R in res.items():
                y = [R["Balls"][f"r{rad:g}_{s}_echo{e + 1}"]["median"] for rad in RADII_MM]
                ax.plot(RADII_MM, [np.nan if v is None else v for v in y], "o-", label=name)
            ax.set_xlabel("ball radius, mm")
            ax.set_ylabel("median EV over the centres")
            ax.set_title(f"echo {e + 1}, {s}", fontsize=9)
            ax.set_ylim(0, 1)
    axs[0, 0].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(path, dpi=70)
    plt.close()


def markdown(res: dict[str, Any]) -> str:
    names = list(res)
    L = ["# Measures per voxel\n"]
    L.append("## The voxels\n")
    L.append("| | " + " | ".join(names) + " |")
    L.append("|---|" + "---|" * len(names))
    for k in ("Voxels", "VolumeMM3", "ColumnsWithLimit", "LimitDepth_p5_p50_p95"):
        L.append(f"| {k} | " + " | ".join(str(res[n]["Voxels"][k]) for n in names) + " |")
    L.append("| ball centres | " + " | ".join(str(res[n]["Centres"]) for n in names) + " |")
    for rad in RADII_MM:
        L.append(f"| voxels per ball, r {rad:g}, median | "
                 + " | ".join(str(res[n]["BallVoxels_median"][f"r{rad:g}"]) for n in names) + " |")
    L.append("\n## Explained variance over the whole patch (EV / EVp)\n")
    L.append("| signal | " + " | ".join(names) + " |")
    L.append("|---|" + "---|" * len(names))
    for s in SIGNALS:
        for e in range(3):
            k = f"{s}_echo{e + 1}"
            L.append(f"| {k} | " + " | ".join(f"{res[n]['Whole'][k]['EV']} / {res[n]['Whole'][k]['EVp']}"
                                              for n in names) + " |")
    L.append("\n## Within a ball: median EV over the centres\n")
    L.append("| signal | radius | " + " | ".join(names) + " |")
    L.append("|---|---|" + "---|" * len(names))
    for s in SIGNALS:
        for e in range(3):
            for rad in RADII_MM:
                k = f"r{rad:g}_{s}_echo{e + 1}"
                L.append(f"| {s}_echo{e + 1} | {rad:g} | " + " | ".join(str(res[n]["Balls"][k]["median"])
                                                                      for n in names) + " |")
    L.append("\n## Within a ball, by the centre's depth (median EV; echo 3)\n")
    for s in SIGNALS:
        for rad in RADII_MM:
            k = f"r{rad:g}_{s}_echo3"
            L.append(f"\n{s}, r {rad:g} mm\n")
            L.append("| depth, mm | " + " | ".join(names) + " |")
            L.append("|---|" + "---|" * len(names))
            for d0, d1 in zip(DEPTH_BINS_MM[:-1], DEPTH_BINS_MM[1:], strict=True):
                bk = f"{d0:g}-{d1:g}"
                L.append(f"| {bk} | " + " | ".join(
                    f"{res[n]['Balls'][k]['by_depth'][bk]['median']} ({res[n]['Balls'][k]['by_depth'][bk]['n']})"
                    for n in names) + " |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main(sys.argv[1:])
