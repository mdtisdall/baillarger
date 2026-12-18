"""Work item 3 of docs/plans/patch-outside-in.md: R2, the Laplace potential
u in the cortex label inside the surface (a reference depth only).

    patch_tau_r2.py BOX_DIR SURFACE_DIR OUT_ROOT FIG_DIR

BOX_DIR is item-1/<box>, SURFACE_DIR a surface candidate's directory of
item 2 (item-2/<box>/<S>), OUT_ROOT item-3/<S>/<box>. Writes
OUT_ROOT/R2/fraction.nii.gz (u, float32, NaN outside its domain) and
OUT_ROOT/R2/run.json, and the level-line figure FIG_DIR/R2-<box>.png.

The domain: the voxels of the cortex label with φ > 0. Each of a domain
voxel's six axis edges (axis a, voxel size h_a) is one of:
- interior: the neighbour is in the domain;
- surface cut: the neighbour has φ <= 0; u = 0 at the crossing, at θ h_a
  from the voxel (θ from φ, linear on the edge: patch_lib.crossing_theta);
- WM face: the neighbour is in the WM label (and φ > 0 there); u = 1 at the
  face between the two voxels, at h_a / 2;
- box face: the neighbour is beyond the grid; no flux (the term is dropped);
- other: the neighbour is none of these (another label inside the surface);
  no flux, counted.

The stencil. The Shortley–Weller form (the 1D non-uniform second
difference 2 / (d₋ + d₊) · [(u₊ − u₀)/d₊ − (u₀ − u₋)/d₋] on each axis) is
built first and its asymmetry is measured: its coefficient on an interior
neighbour is 2 / ((d₋ + d₊) h_a), which differs between the two ends of an
edge next to a cut or a WM face, and no single row scale removes that when
the three axes' d₋ + d₊ differ. The solved system is therefore the
symmetric finite-volume form: row i is Σ_e c_e (u_i − u_e) = 0 over the
voxel's edges, with c_e = 1 / (h_a · d_e), d_e = h_a (interior; u_e the
neighbour's unknown), θ h_a (surface cut; u_e = 0) or h_a / 2 (WM face;
u_e = 1); box faces and "other" edges have no term. Both forms are exact
for a field linear along an axis between Dirichlet points.

A 6-connected piece of the domain with no surface cut and no WM face has no
Dirichlet value (u undetermined): it is left out of the solve, NaN in the
file, and counted.

CG: scipy.sparse.linalg.cg, rtol 1e-8, with the Jacobi (diagonal)
preconditioner; the final relative residual ||b − A u|| / ||b|| is
computed again after the solve.

The code check (run first): on synthetic slabs between a plane surface and
a parallel plane WM face, one per axis, u is linear; the largest error is
reported.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy import ndimage as ndi

import patch_lib as PL
import patch_tau_lib as TL

RTOL = 1e-8
LEVELS = np.arange(0.1, 1.0, 0.1)


# ------------------------------------------------------------------ the system

def build(phi: np.ndarray, cortex: np.ndarray, wm: np.ndarray, vox: np.ndarray) -> dict:
    """The domain, both stencils (Shortley–Weller and finite-volume) and the
    edge counts."""
    dom = cortex & (phi > 0)
    ijk = np.argwhere(dom)
    n = len(ijk)
    idx = -np.ones(phi.shape, np.int64)
    idx[tuple(ijk.T)] = np.arange(n)
    shape = np.array(phi.shape)
    me = np.arange(n)

    counts = {"DomainVoxels": int(n), "InteriorEdges": 0, "SurfaceCutEdges": 0, "WMFaces": 0,
              "BoxFaceEdges": 0, "OtherNoFluxEdges": 0, "WMNeighbourOutsideSurface": 0}
    other_labels: dict[int, int] = {}
    theta_min = np.inf

    # per voxel and axis: the distance to each side's Dirichlet point or neighbour (NaN: no flux),
    # and that side's kind (0 interior, 1 cut, 2 WM, 3 none)
    fv_diag = np.zeros(n)
    b = np.zeros(n)
    fv_r: list[np.ndarray] = []
    fv_c: list[np.ndarray] = []
    fv_v: list[np.ndarray] = []
    sw_r: list[np.ndarray] = []
    sw_c: list[np.ndarray] = []
    sw_v: list[np.ndarray] = []
    sw_diag = np.zeros(n)
    sw_b = np.zeros(n)
    dirichlet = np.zeros(n, bool)

    for a in range(3):
        h = float(vox[a])
        side_d = {}
        side_kind = {}
        side_j = {}
        for d in (-1, 1):
            nb = ijk.copy()
            nb[:, a] += d
            inb = (nb[:, a] >= 0) & (nb[:, a] < shape[a])
            nbc = np.clip(nb, 0, shape - 1)
            j = np.where(inb, idx[tuple(nbc.T)], -1)
            phin = phi[tuple(nbc.T)]
            wmn = wm[tuple(nbc.T)]
            k = np.full(n, 3, np.int8)
            dist = np.full(n, np.nan)
            m_int = inb & (j >= 0)
            m_cut = inb & ~m_int & (phin <= 0)
            m_wm = inb & ~m_int & ~m_cut & wmn
            m_oth = inb & ~m_int & ~m_cut & ~m_wm
            k[m_int], dist[m_int] = 0, h
            th = TL.PL.crossing_theta(phi, a, d)[tuple(ijk[m_cut].T)]
            if np.any(~np.isfinite(th)):
                raise AssertionError("a surface cut edge without a crossing")
            if len(th):
                theta_min = min(theta_min, float(th.min()))
            k[m_cut], dist[m_cut] = 1, th * h
            k[m_wm], dist[m_wm] = 2, h / 2
            counts["InteriorEdges"] += int(m_int.sum())  # each interior edge seen twice; halved below
            counts["SurfaceCutEdges"] += int(m_cut.sum())
            counts["WMFaces"] += int(m_wm.sum())
            counts["BoxFaceEdges"] += int((~inb).sum())
            counts["OtherNoFluxEdges"] += int(m_oth.sum())
            counts["WMNeighbourOutsideSurface"] += int((m_cut & wmn).sum())
            if m_oth.any():
                labs, cnt = np.unique(_labels_at(nbc[m_oth]), return_counts=True)
                for lab_, c_ in zip(labs.tolist(), cnt.tolist()):
                    other_labels[int(lab_)] = other_labels.get(int(lab_), 0) + int(c_)
            dirichlet |= m_cut | m_wm
            side_d[d], side_kind[d], side_j[d] = dist, k, j

            # finite volume: c = 1 / (h d_e)
            c = np.where(k < 3, 1.0 / (h * np.where(np.isfinite(dist), dist, 1.0)), 0.0)
            fv_diag += c
            b += np.where(k == 2, c, 0.0)
            fv_r.append(me[m_int])
            fv_c.append(j[m_int])
            fv_v.append(-c[m_int])

        # Shortley–Weller on this axis, row as −u'' (positive diagonal)
        dm, dp = side_d[-1], side_d[1]
        km, kp = side_kind[-1], side_kind[1]
        both = (km < 3) & (kp < 3)
        # a side with no flux (box face, other): that term dropped, the other side's flux
        # divided by h, as in the finite-volume form
        s = np.where(both, 2.0 / np.where(both, dm + dp, 1.0), 1.0 / h)
        for d, dd, kk in ((-1, dm, km), (1, dp, kp)):
            use = kk < 3
            c = np.where(use, s / np.where(use, dd, 1.0), 0.0)
            sw_diag += c
            sw_b += np.where(kk == 2, c, 0.0)
            mi = kk == 0
            sw_r.append(me[mi])
            sw_c.append(side_j[d][mi])
            sw_v.append(-c[mi])

    counts["InteriorEdges"] //= 2
    A = sp.csr_matrix((np.concatenate(fv_v), (np.concatenate(fv_r), np.concatenate(fv_c))), shape=(n, n))
    A = (A + sp.diags(fv_diag)).tocsr()
    S = sp.csr_matrix((np.concatenate(sw_v), (np.concatenate(sw_r), np.concatenate(sw_c))), shape=(n, n))
    S = (S + sp.diags(sw_diag)).tocsr()
    return {"dom": dom, "ijk": ijk, "idx": idx, "A": A, "b": b, "S": S, "Sb": sw_b,
            "dirichlet": dirichlet, "counts": counts, "other_labels": other_labels,
            "theta_min": float(theta_min) if np.isfinite(theta_min) else None}


_LABELS: np.ndarray | None = None


def _labels_at(ijk: np.ndarray) -> np.ndarray:
    if _LABELS is None:
        return np.full(len(ijk), -1)
    return _LABELS[tuple(ijk.T)]


def asymmetry(M: sp.csr_matrix) -> float:
    """max |M − Mᵀ| / max |M|."""
    D = (M - M.T).tocoo()
    return float(np.abs(D.data).max() / np.abs(M.data).max()) if D.nnz else 0.0


def asymmetric_entries(M: sp.csr_matrix) -> int:
    """The number of off-diagonal pairs (i < j) with M_ij != M_ji (relative 1e-12)."""
    D = sp.triu(M - M.T, k=1).tocoo()
    scale = float(np.abs(M.data).max())
    return int((np.abs(D.data) > 1e-12 * scale).sum())


def solve(A: sp.csr_matrix, b: np.ndarray, x0: np.ndarray | None = None) -> tuple[np.ndarray, int, float, int]:
    """CG with the Jacobi preconditioner. (u, iterations, relative residual, info)."""
    it = [0]

    def cb(_x: np.ndarray) -> None:
        it[0] += 1

    dinv = 1.0 / A.diagonal()
    M = spla.LinearOperator(A.shape, matvec=lambda x: dinv * x, dtype=np.float64)
    u, info = spla.cg(A, b, x0=x0, rtol=RTOL, atol=0.0, M=M, callback=cb, maxiter=20 * A.shape[0])
    nb = float(np.linalg.norm(b))
    res = float(np.linalg.norm(b - A @ u) / nb) if nb > 0 else float(np.linalg.norm(A @ u))
    return u, it[0], res, int(info)


def potential(phi: np.ndarray, cortex: np.ndarray, wm: np.ndarray, vox: np.ndarray) -> dict:
    """u on the grid (NaN outside the domain and in the pieces with no
    Dirichlet value), with the counts, the stencil checks and the CG record."""
    sysd = build(phi, cortex, wm, vox)
    A, b, dom = sysd["A"], sysd["b"], sysd["dom"]
    ijk = sysd["ijk"]
    n = A.shape[0]
    # 6-connected pieces of the domain; those with no Dirichlet edge are left out
    lab, npieces = ndi.label(dom)
    pl = lab[tuple(ijk.T)]
    has = np.zeros(npieces + 1, bool)
    np.logical_or.at(has, pl, sysd["dirichlet"])
    keep = has[pl]
    sizes = np.bincount(pl, minlength=npieces + 1)
    free_pieces = np.flatnonzero(~has[1:]) + 1
    rec = dict(sysd["counts"])
    rec.update(
        DomainPieces=int(npieces),
        PiecesWithoutDirichlet=int(len(free_pieces)),
        VoxelsWithoutDirichlet=int(sizes[free_pieces].sum()),
        LargestPieceVoxels=int(sizes[1:].max()) if npieces else 0,
        ThetaMin=sysd["theta_min"],
        OtherNeighbourLabels={str(k): v for k, v in sorted(sysd["other_labels"].items())},
    )
    # symmetry
    rec["FVAsymmetry"] = asymmetry(A)
    rec["SWAsymmetry"] = asymmetry(sysd["S"])
    rec["SWAsymmetricPairs"] = asymmetric_entries(sysd["S"])
    rec["FVAsymmetricPairs"] = asymmetric_entries(A)
    # the solve over the kept rows (the left-out pieces have no coupling to the rest)
    Ak = A[keep][:, keep].tocsr()
    bk = b[keep]
    t0 = time.time()
    uk, iters, res, info = solve(Ak, bk)
    rec.update(CGUnknowns=int(keep.sum()), CGIterations=iters, CGRelativeResidual=res, CGInfo=info,
               CGSeconds=round(time.time() - t0, 2))
    u = np.full(n, np.nan)
    u[keep] = uk
    grid = np.full(phi.shape, np.nan)
    grid[dom] = u
    fin = np.isfinite(u)
    rec.update(UMin=float(np.nanmin(u)) if fin.any() else None,
               UMax=float(np.nanmax(u)) if fin.any() else None,
               UBelow0=int((u[fin] < 0).sum()), UAbove1=int((u[fin] > 1).sum()),
               UBelowMinus1e6=int((u[fin] < -1e-6).sum()), UAbove1Plus1e6=int((u[fin] > 1 + 1e-6).sum()))
    return {"u": grid, "rec": rec}


# ------------------------------------------------------------------ the code check

def slab_check(vox: np.ndarray) -> dict:
    """One slab per axis: the surface plane at voxel 3.3 along the axis
    (tissue above), WM from voxel 14 on (its face at 13.5), cortex label
    between, box faces no flux. u = (x − 3.3) / (13.5 − 3.3)."""
    out = {}
    for a in range(3):
        shape = [12, 11, 10]
        shape[a] = 20
        pos = np.indices(shape, dtype=np.float64)[a]
        phi = ((pos - 3.3) * vox[a]).astype(np.float32)
        wm = pos >= 14
        cortex = ~wm
        r = potential(phi, cortex, wm, vox)
        u = r["u"]
        exact = (pos - 3.3) / (13.5 - 3.3)
        m = np.isfinite(u)
        out[f"axis{a}"] = {"MaxError": float(np.abs(u[m] - exact[m]).max()), "Voxels": int(m.sum()),
                           "CGIterations": r["rec"]["CGIterations"],
                           "FVAsymmetry": r["rec"]["FVAsymmetry"], "SWAsymmetry": r["rec"]["SWAsymmetry"]}
    return out


# ------------------------------------------------------------------ main

def main(argv: list[str]) -> int:
    global _LABELS
    if len(argv) != 4:
        print(__doc__)
        return 64
    box_dir, surf_dir, out_root, fig_dir = (Path(x) for x in argv)
    out = out_root / "R2"
    run = PL.Run(out, {"Stencil": "finite-volume 7-point; cut edge c = 1/(h θh); WM face c = 1/(h h/2)",
                       "CGRtol": RTOL, "Preconditioner": "Jacobi", "Levels": LEVELS.round(2).tolist()})
    box = PL.load_box(box_dir)
    vox = np.asarray(box.vox, np.float64)

    chk = slab_check(vox)
    run.rec["SlabCheck"] = chk
    run.note(f"slab check: max error {max(v['MaxError'] for v in chk.values()):.3e}")

    surf = TL.load_surface(surf_dir, box)
    _LABELS = box.dseg
    labels, lcount = np.unique(box.dseg, return_counts=True)
    run.count(BoxLabels={str(int(k)): int(v) for k, v in zip(labels, lcount)})
    r = potential(surf.phi, box.cortex, box.wm, vox)
    run.count(**r["rec"])
    rc = r["rec"]
    run.note(f"domain {rc['DomainVoxels']}, cut {rc['SurfaceCutEdges']}, WM faces {rc['WMFaces']}, "
             f"box faces {rc['BoxFaceEdges']}, other {rc['OtherNoFluxEdges']}; "
             f"CG {rc['CGIterations']} it, residual {rc['CGRelativeResidual']:.2e}; "
             f"u [{rc['UMin']}, {rc['UMax']}], <0: {rc['UBelow0']}, >1: {rc['UAbove1']}; "
             f"asym FV {rc['FVAsymmetry']:.2e} SW {rc['SWAsymmetry']:.2e} "
             f"({rc['SWAsymmetricPairs']} pairs)")
    TL.write_field(out, TL.FRACTION, r["u"], box)
    fig = TL.level_figure(box, {"R2": r["u"]}, surf.phi, Path(fig_dir) / f"R2-{box_dir.name}.png",
                          levels=LEVELS, title="R2: Laplace potential u, levels 0.1 … 0.9, surface cyan")
    run.rec["Figure"] = str(fig)
    p = run.done()
    print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
