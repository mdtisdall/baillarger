"""Work item 4 of docs/plans/patch-outside-in.md: the column direction, no
fit (F5). En-face images of the columns' echoes at fixed coordinates, their
structure tensor on the flat grid, and how far two column sets from the same
vertices are apart.

    patch_d3_direction.py BOX_DIR SURFACE_DIR OUT_DIR FIG_DIR NAME=START_DIR:SUFFIX NAME=START_DIR:SUFFIX

Each column set: START_DIR/columns-end4.4<SUFFIX>/columns.npz (patch_d3_lib.
load_columns). The first two are compared vertex by vertex.

- En-face image at coordinate c (COORDS; each set's own u = −τ_start, mm for
  D0, arbitrary units for the others): log echo (2 and 3) of each column at
  its sample nearest c (step 0.04, so the sample is c itself), placed on the
  flat grid of the columns file (grid_col: the nearest column within one
  grid step, 0.16 mm); NaN where no column or the sample is not valid.
- Structure tensor on the grid (spacing h = the grid step): the image
  smoothed at the derivative scale SIG_D_MM by normalised convolution (the
  Gaussian of the finite cells over the Gaussian of the mask); its gradient
  by central differences / h at the cells whose four neighbours are finite;
  J = ∇f ∇fᵀ averaged over the window SIG_W_MM (Gaussian, normalised
  convolution over the cells with a gradient). Coherence = (λ1 − λ2) / (λ1 +
  λ2); the dominant gradient direction θ = ½ atan2(2 J_uv, J_uu − J_vv) in
  the flat map, the streaks run at θ + 90°. Reported over the cells with a
  gradient: coherence p50 / p90, and the circular spread of the streak
  direction (axial: the mean resultant length of exp(2iθ) weighted by
  coherence).
- Separation of the two sets at the same vertex: the points at coordinate c
  (unfold_xyz, box voxels → scanner mm) d = p_B − p_A; |d| and its part
  perpendicular to the vertex normal (|d − (d·n) n|), p50 / p90 / max; a
  map at SEP_MAP_COORD.
- The flat-map distortion at depth: for each set, the distance of the
  column's point at c from its start's normal line (the line through xyz0
  along the vertex normal n): |q − (q·n) n|, q = p(c) − xyz0, p50 / p90 /
  max. The flat positions (uv) are the start's, so this is how far a
  column's en-face sample is from where the map draws it.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from scipy import ndimage as ndi

import patch_d3_lib as DL
import patch_lib as PL
import patch_surface_lib as SL

COORDS = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
ECHOES = (1, 2)  # 0-based: echoes 2 and 3
SIG_D_MM = 0.16
SIG_W_MM = 0.64
SEP_MAP_COORD = 3.0


def pq(x: np.ndarray, q: list[float]) -> list[float] | None:
    x = x[np.isfinite(x)]
    return [round(float(v), 4) for v in np.percentile(x, q)] if x.size else None


def nconv(f: np.ndarray, m: np.ndarray, sig: float) -> tuple[np.ndarray, np.ndarray]:
    a = ndi.gaussian_filter(np.where(m, f, 0.0), sig, mode="constant")
    b = ndi.gaussian_filter(m.astype(float), sig, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(m, a / b, np.nan), b


def structure(img: np.ndarray, h: float) -> dict[str, np.ndarray]:
    m = np.isfinite(img)
    fs, _ = nconv(img, m, SIG_D_MM / h)
    fin = np.isfinite(fs)
    gu = np.full(img.shape, np.nan)
    gv = np.full(img.shape, np.nan)
    gu[1:-1] = (fs[2:] - fs[:-2]) / (2 * h)
    gv[:, 1:-1] = (fs[:, 2:] - fs[:, :-2]) / (2 * h)
    ok = np.isfinite(gu) & np.isfinite(gv) & fin
    sw = SIG_W_MM / h
    Juu, _ = nconv(gu * gu, ok, sw)
    Juv, _ = nconv(gu * gv, ok, sw)
    Jvv, _ = nconv(gv * gv, ok, sw)
    tr = Juu + Jvv
    with np.errstate(invalid="ignore", divide="ignore"):
        coh = np.sqrt((Juu - Jvv) ** 2 + 4 * Juv**2) / tr
    th = 0.5 * np.arctan2(2 * Juv, Juu - Jvv)
    return dict(coh=np.where(ok, coh, np.nan), theta=np.where(ok, th, np.nan), ok=ok)


def summary(st: dict[str, np.ndarray]) -> dict[str, Any]:
    c, th, ok = st["coh"], st["theta"], st["ok"] & np.isfinite(st["coh"])
    w = c[ok]
    R = float(np.abs(np.sum(w * np.exp(2j * (th[ok] + np.pi / 2)))) / max(np.sum(w), 1e-12))
    mean_dir = float(np.degrees(0.5 * np.angle(np.sum(w * np.exp(2j * (th[ok] + np.pi / 2))))))
    return dict(Cells=int(ok.sum()), Coherence_p50_p90=pq(c[ok], [50, 90]),
                StreakDirection_meanDeg=round(mean_dir, 1), StreakDirection_R=round(R, 4))


def main(argv: list[str]) -> None:
    if len(argv) < 6:
        raise SystemExit(__doc__)
    box_dir, surf_dir, out_dir, fig_dir = (Path(x) for x in argv[:4])
    sets = []
    for a in argv[4:]:
        nm, rest = a.split("=")
        sd, suf = rest.rsplit(":", 1)
        sets.append((nm, Path(sd), suf))
    run = PL.Run(out_dir, dict(Coords=list(COORDS), Echoes1Based=[e + 1 for e in ECHOES], SigDmm=SIG_D_MM,
                               SigWmm=SIG_W_MM, Sets={nm: f"{sd}/columns-end4.4{suf}" for nm, sd, suf in sets}))
    box = PL.load_box(box_dir)
    s = SL.read_surface(surf_dir, box)
    nrm = s.normals
    C = {nm: DL.load_columns(sd, suffix=suf) for nm, sd, suf in sets}
    res: dict[str, Any] = {}
    imgs: dict[tuple[str, int, float], np.ndarray] = {}
    sts: dict[tuple[str, int, float], dict[str, np.ndarray]] = {}
    pts: dict[str, np.ndarray] = {}
    for nm, cols in C.items():
        gc = cols.raw["grid_col"]
        h = float(np.round(np.diff(cols.raw["grid_u"]).mean(), 6))
        rec: dict[str, Any] = dict(GridMM=h, Columns=len(cols.vertex), Distortion={})
        P = box.to_mm(cols.xyz)  # (N, n, 3) scanner mm, NaN where not reached
        pts[nm] = P
        x0 = np.asarray(cols.raw["xyz0"], np.float64)
        n0 = nrm[cols.vertex]
        for c in COORDS:
            j = int(round(c / DL.STEP))
            q = P[:, j] - x0
            perp = np.linalg.norm(q - (q * n0).sum(1, keepdims=True) * n0, axis=1)
            rec["Distortion"][f"{c:g}"] = dict(p50_p90_max=pq(perp, [50, 90, 100]), n=int(np.isfinite(perp).sum()))
            for e in ECHOES:
                val = np.where(cols.valid[:, j], np.log(np.where(cols.valid[:, j], cols.echoes[:, j, e], 1.0)), np.nan)
                img = np.where(gc >= 0, val[np.maximum(gc, 0)], np.nan)
                st = structure(img, h)
                imgs[(nm, e, c)], sts[(nm, e, c)] = img, st
                rec.setdefault(f"Echo{e + 1}", {})[f"{c:g}"] = summary(st)
        res[nm] = rec
    (a, A), (b, B) = list(C.items())[:2]
    ia = {int(v): i for i, v in enumerate(A.vertex)}
    jb = np.array([ia.get(int(v), -1) for v in B.vertex])
    has = jb >= 0
    sep: dict[str, Any] = dict(SharedVertices=int(has.sum()))
    sep_map = None
    for c in COORDS:
        j = int(round(c / DL.STEP))
        pa = pts[a][jb[has], j]
        pb = pts[b][has, j]
        d = pb - pa
        n0 = nrm[B.vertex[has]]
        perp = np.linalg.norm(d - (d * n0).sum(1, keepdims=True) * n0, axis=1)
        sep[f"{c:g}"] = dict(Abs3D_p50_p90_max=pq(np.linalg.norm(d, axis=1), [50, 90, 100]),
                             Tangential_p50_p90_max=pq(perp, [50, 90, 100]), n=int(np.isfinite(perp).sum()))
        if abs(c - SEP_MAP_COORD) < 1e-9:
            full = np.full(len(B.vertex), np.nan)
            full[has] = perp
            sep_map = full
    res[f"Separation_{b}_vs_{a}"] = sep
    run.count(**res)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(C)
    for e in ECHOES:
        fig, ax = plt.subplots(len(COORDS), 2 * len(names), figsize=(4.2 * 2 * len(names), 3.6 * len(COORDS)),
                               constrained_layout=True, squeeze=False)
        for i, c in enumerate(COORDS):
            for k, nm in enumerate(names):
                cols = C[nm]
                gu, gv = cols.raw["grid_u"], cols.raw["grid_v"]
                ext = (gu[0] - 0.08, gu[-1] + 0.08, gv[0] - 0.08, gv[-1] + 0.08)
                img = imgs[(nm, e, c)]
                lo, hi = np.nanpercentile(img, [1, 99]) if np.isfinite(img).any() else (0, 1)
                ax[i, 2 * k].imshow(img.T, origin="lower", cmap="gray", vmin=lo, vmax=hi, extent=ext)
                ax[i, 2 * k].set_title(f"{nm}: log echo {e + 1} at coordinate {c:g}", fontsize=8)
                st = sts[(nm, e, c)]
                im = ax[i, 2 * k + 1].imshow(st["coh"].T, origin="lower", cmap="viridis", vmin=0, vmax=1, extent=ext)
                U, V = np.meshgrid(gu, gv, indexing="ij")
                sl = (slice(None, None, 3), slice(None, None, 3))
                t = st["theta"][sl] + np.pi / 2
                ok = np.isfinite(t)
                ax[i, 2 * k + 1].quiver(U[sl][ok], V[sl][ok], np.cos(t[ok]), np.sin(t[ok]), color="w",
                                        headwidth=0, headlength=0, headaxislength=0, pivot="middle", scale=40,
                                        width=0.003)
                ax[i, 2 * k + 1].set_title(f"{nm}: coherence (streaks: white)", fontsize=8)
                fig.colorbar(im, ax=ax[i, 2 * k + 1], shrink=0.7)
        fig.savefig(fig_dir / f"d3-direction-echo{e + 1}.png", dpi=60)
        plt.close(fig)
    if sep_map is not None:
        gc = B.raw["grid_col"]
        img = np.where(gc >= 0, sep_map[np.maximum(gc, 0)], np.nan)
        gu, gv = B.raw["grid_u"], B.raw["grid_v"]
        fig, ax = plt.subplots(figsize=(6.5, 5.5), constrained_layout=True)
        im = ax.imshow(img.T, origin="lower", cmap="magma", extent=(gu[0] - 0.08, gu[-1] + 0.08, gv[0] - 0.08,
                                                                     gv[-1] + 0.08))
        fig.colorbar(im, ax=ax, label="mm, perpendicular to the vertex normal")
        ax.set_title(f"{b} − {a}: tangential separation at coordinate {SEP_MAP_COORD:g}", fontsize=9)
        fig.savefig(fig_dir / "d3-direction-separation.png", dpi=80)
        plt.close(fig)
    run.done()
    print("done")


if __name__ == "__main__":
    main(sys.argv[1:])
