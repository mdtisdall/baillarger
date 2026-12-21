"""Work item 3 of docs/plans/patch-outside-in.md: D2, a least-squares field
from the top ("Step 2: τ", "D2"), with its stages, its noise-floor run from
D1 and its grid check.

    patch_tau_d2.py BOX_DIR SURFACE_DIR NOISE OUT_ROOT FIG_DIR
                    [--start D1_TAU] [--grid-check] [--checks-only]

BOX_DIR: a crop set of item 1 (item-1/<box>). SURFACE_DIR: a surface
candidate of item 2 (item-2/<box>/<S>). NOISE: the orient noise file.
OUT_ROOT: item-3/<S>/<box>. FIG_DIR: the progress figures.

What a call runs:
- no flag: the code checks, then the stages D2a, D2b, D2c from D0 →
  OUT_ROOT/D2<x>/tau_stage-<x>_solve-<n>.nii.gz, OUT_ROOT/D2<x>/tau.nii.gz,
  OUT_ROOT/D2<x>/run.json (with "CodeChecks"); FIG_DIR/D2<x>-<box>.png.
- --checks-only: the code checks alone → OUT_ROOT/D2-checks/run.json.
- --start D1_TAU: the stages a, b, c with D1's τ as the start and its unit
  gradient as the first ĝ₀ → OUT_ROOT/D2c-fromD1/ (all solves' files,
  tau.nii.gz = stage c's last, one run.json); FIG_DIR/D2c-fromD1-<box>.png
  (one row of panels per stage: three figures, -a, -b, -c).
- --grid-check: the stages a, b, c in the small box, on the voxel grid and on
  the grid of half the voxel size → OUT_ROOT/D2-grid/{voxel,fine}/, the
  difference in OUT_ROOT/D2-grid/run.json; FIG_DIR/D2-grid-<box>.png.

The data normal n̂ and c come from patch_tau_lib.data_normal, cached at
OUT_ROOT/../../<box>/orient.npz (read if it exists). Variants (options):
--orient-dilate-mm D (the cortex label dilated by D; default 0.48, cached
at OUT_ROOT/../../<box>/orient-dil<D>mm.npz) or --orient-omega (the tissue of
Ω as the mask, no label; cached at OUT_ROOT/orient-wO.npz). A variant's
candidates carry its suffix (patch_tau_lib.orient_variant: -w12, -wO):
OUT_ROOT/D2a-w12 ... --stages: the stages to run, in order (default abc; a
later stage starts from the one before, so "a" alone is D2a only).

The residuals (all linear in τ; τ in mm; h_a the voxel size along axis a in
mm; ĝ₀ the lagged unit direction in which τ rises):
- Pull, on every 6-neighbour edge i → j = i + e_a of Ω (u = e_a):
  [(τ_j − τ_i)/h_a − ĝ₀(mid)·u] / (√2 σ_p), ĝ₀(mid) = unit(ĝ₀(i) + ĝ₀(j)).
  On every edge from a voxel i of Ω to a neighbour i + d e_a with φ ≤ 0
  (u = d e_a, crossing at θ, patch_lib.crossing_theta):
  √θ [(0 − τ_i)/(θ h_a) − ĝ₀(i)·u] / (√2 σ_p). An edge to a voxel with φ > 0
  that is not in Ω (Ω's far edge) or beyond the box has no residual.
- Alignment, at every Ω voxel with a data normal (c > 0 and |n̂| > 0) whose
  three axis derivatives exist: √(κ c) (I − n̂n̂ᵀ) ∇τ, 3 rows; ∇τ by
  patch_tau_lib.gradient_matrices (central differences inside, the plan's
  three-point derivative next to the surface, one-sided at Ω's far edge and
  the box's faces). Voxels with a data normal but an axis without a
  derivative are left out (counted).
- Smoothness (D2b, D2c), at every Ω voxel whose 3 × 3 × 3 stencil (all 27
  voxels) is in Ω: the 9 components of P H P / (√2 σ_t), P = I − ĝ₀ĝ₀ᵀ,
  H by second differences:
    H_aa = [τ(x + e_a) − 2 τ(x) + τ(x − e_a)] / h_a²,
    H_ab = [τ(x+e_a+e_b) − τ(x+e_a−e_b) − τ(x−e_a+e_b) + τ(x−e_a−e_b)] / (4 h_a h_b).
  All 9 components are rows (the off-diagonal ones twice, as P H P is
  symmetric: the sum of squares is the Frobenius norm²).
- Equal volume (D2c), at the same voxels: √w_eq (tr H − 2 ĝ₀ᵀ H ĝ₀).
- First values (the plan's, from global_tau_energy.py on
  claude/tau-shell-cc08e1): κ = 4, σ_p = log 2, σ_t = 1 mm⁻¹,
  w_eq = 0.569 / (2 · 1 mm²) = 0.2845 mm² (that file's W_EQ / (2 A) with the
  area A replaced by 1 mm², as the plan says).

The unknowns are τ at the Ω voxels whose distance to the mesh (D0) is at least
0.05 voxel = 0.05 · 0.16 mm = 0.008 mm; the others are fixed at −D0
(patch_tau_lib.split moves them to the right-hand side). The same 0.008 mm is
used on the fine grid of the grid check (a length, not a fraction of the fine
voxel).

ĝ₀: ĝ_D0 (patch_tau_lib.omega) for the first solve of D2a; after each solve
the unit gradient of that solve's τ (patch_tau_lib.gradient: central
differences; the three-point derivative next to the surface). Where that
gradient has an axis without a derivative or is 0, the voxel keeps its
previous ĝ₀ (counted as "GFallback"). In --start, the first ĝ₀ is D1's unit
gradient by the same rule (fallback ĝ_D0 where it does not exist), and D1's τ
is the start of the free unknowns (D0 where D1 is NaN, counted).

Axes and directions: the box's affine is checked to be diagonal up to sign
and permutation (it is diagonal with positive entries for these boxes). All
vectors (ĝ₀, n̂, ∇τ) are in the box-voxel axes, with each component in mm
(the voxel axis a scaled by h_a), which is an orthonormal frame when the
affine is diagonal; a negative diagonal entry or a permutation would only
relabel or flip axes of that frame and is not used further (the run stops if
the affine has off-diagonal terms after a permutation).

Solve: CG (scipy.sparse.linalg.cg, rtol 1e-8 relative to the right-hand
side's norm, atol 0, maxiter MAXITER) on the normal equations AᵀA x = Aᵀb over
the free unknowns. The first-order part (pull + alignment) is an assembled
sparse matrix; the second-order part is applied as products: Hᵀ (WᵀW (H x)),
with H the 6 Hessian entries' stencils (sparse) and W the per-voxel 10 × 6
weights of the lagged ĝ₀ (WᵀW stored, 6 × 6 per voxel). Preconditioner: one
V-cycle of pyamg's smoothed_aggregation_solver (symmetric, Jacobi smoother as
streamlines.fitted_field) built on the pull's own normal matrix A_pᵀA_p (a
7-point graph Laplacian over the free unknowns), built once per problem (the
pull's matrix does not depend on ĝ₀). The CG start is the previous τ. The
change is not damped.

Grid check: the small box is the centre ± 56 voxels of the box arrays (113
per axis; φ, n̂, c, echoes and labels sliced); its mesh is rebuilt from the
sliced φ (marching tetrahedra, as item 2 writes its meshes). The fine grid has
224 nodes per axis at the small box's voxel coordinates m/2, m = 0 … 223 (so
fine node 2k is coarse voxel k, k = 0 … 111; coarse voxel 112 has no fine
node), voxel size h/2. φ and c are trilinear on it. n̂ is sign-free, so the
tensor n̂n̂ᵀ (6 components, 0 where there is no data normal) is interpolated
trilinearly and n̂ is its principal eigenvector (unit); this is the
sign-agnostic form of "interpolate and renormalise". The fine mesh is the
marching tetrahedra of the fine φ; Ω, D0 and ĝ_D0 are recomputed on it. The
weights are the same. The difference is fine τ at the even nodes minus voxel
τ, at the patch's voxels (sliced patch mask) where both exist.

Code checks: a 64³ grid with the box's voxel size, mm = voxel × size, as
patch_tau_d0.py: a plane with normal (1, 0, 0) and one with normal ∝
(1, 2, 0.5), through the grid's middle, tissue on the normal's side, no data
normal. Each stage's every solve is compared with the exact depth φ at the Ω
voxels ≥ 2 mm from every face whose foot point on the plane is also ≥ 2 mm
inside; tolerance 0.02 mm. A failure is recorded, the run goes on.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pyamg
import scipy.sparse as sp
from scipy import ndimage as ndi
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import LinearOperator, cg

import patch_lib as PL
import patch_tau_lib as TL
from baillarger.mesh import marching_tetrahedra

# ------------------------------------------------------------------ settings (first values)

KAPPA = 4.0
SIGMA_P = float(np.log(2.0))
SIGMA_T = 1.0  # mm⁻¹
W_EQ = 0.569 / (2.0 * 1.0)  # mm²
FIX_MM = 0.05 * PL.H  # 0.008 mm
CG_RTOL = 1e-8
MAXITER = 20000
SOLVES = 3
STAGES = ("a", "b", "c")
STAGE_TERMS = {"a": ("pull", "align"), "b": ("pull", "align", "smooth"),
               "c": ("pull", "align", "smooth", "equal")}
SMALL_HALF = 56
FINE_N = 224
CHECK_N = 64
CHECK_TOL = 0.02
OBLIQUE = (1.0, 2.0, 0.5)
#: a run whose memory estimate exceeds this is not started (--mem-limit-gb)
MEM_LIMIT_GB = 16.0
CHUNK = 500_000
PCTS = [0, 1, 5, 25, 50, 75, 95, 99, 100]
#: the 6 Hessian entries
HPAIRS = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
T_START = time.time()
_SMOOTH = ("jacobi", {"omega": 4.0 / 3.0, "degree": 1, "weighting": "local"})


def pct(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x)
    if x.size == 0:
        return {}
    v = np.percentile(x, PCTS)
    return {f"p{p}": round(float(a), 6) for p, a in zip(PCTS, v)}


def log(s: str) -> None:
    print(time.strftime("%H:%M:%S"), s, flush=True)


def check_affine(A: np.ndarray) -> str:
    """The affine's 3 × 3 is diagonal up to sign and permutation; returns a
    description, raises otherwise."""
    M = np.asarray(A, np.float64)[:3, :3]
    big = np.abs(M) > 1e-6 * np.abs(M).max()
    if not (big.sum(0) == 1).all() or not (big.sum(1) == 1).all():
        raise SystemExit(f"affine not diagonal up to sign/permutation:\n{M}")
    perm = np.argmax(big, axis=0)
    signs = np.sign(M[perm, np.arange(3)])
    return f"voxel axis a -> scanner axis {perm.tolist()}, signs {signs.tolist()}"


# ------------------------------------------------------------------ the problem

@dataclasses.dataclass
class Data:
    """What a D2 problem needs on one grid."""

    phi: np.ndarray
    om: TL.Omega
    vox: np.ndarray
    nhat: np.ndarray  # (n, 3) at Ω's unknowns, 0 where none
    coh: np.ndarray   # (n,)


def _offset_rows(om: TL.Omega, rows_ijk: np.ndarray, terms: list[tuple[tuple[int, int, int], float]]) -> sp.csr_matrix:
    """A sparse (len(rows_ijk) × n) matrix: row r = Σ w · x[ijk_r + offset]
    (every offset voxel must be in Ω)."""
    m = len(rows_ijk)
    R, C, V = [], [], []
    me = np.arange(m)
    for off, w in terms:
        j = om.idx[tuple((rows_ijk + np.asarray(off)).T)]
        if np.any(j < 0):
            raise AssertionError("a Hessian stencil voxel outside Ω")
        R.append(me)
        C.append(j)
        V.append(np.full(m, w))
    return sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(m, om.n))


def hessian_matrices(om: TL.Omega, rows_ijk: np.ndarray, vox: np.ndarray) -> list[sp.csr_matrix]:
    """The 6 entries of H (HPAIRS order) by second differences."""
    out = []
    for a, b in HPAIRS:
        if a == b:
            e = [0, 0, 0]
            e[a] = 1
            em = tuple(-x for x in e)
            h2 = vox[a] ** 2
            out.append(_offset_rows(om, rows_ijk, [(tuple(e), 1 / h2), ((0, 0, 0), -2 / h2), (em, 1 / h2)]))
        else:
            w = 1.0 / (4 * vox[a] * vox[b])
            t = []
            for sa, sb, s in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
                o = [0, 0, 0]
                o[a], o[b] = sa, sb
                t.append((tuple(o), s * w))
            out.append(_offset_rows(om, rows_ijk, t))
    return out


def unit(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nrm = np.linalg.norm(v, axis=-1, keepdims=True)
    ok = np.isfinite(nrm[..., 0]) & (nrm[..., 0] > 0)
    out = np.zeros_like(v)
    out[ok] = v[ok] / nrm[ok]
    return out, ok


def second_order_weights(g: np.ndarray, with_eq: bool) -> np.ndarray:
    """W (m, 9 or 10, 6): rows the 9 components of P H P / (√2 σ_t) (row 3a+b)
    and √w_eq (tr H − 2 gᵀHg), columns the 6 Hessian entries."""
    m = len(g)
    P = np.eye(3)[None] - g[:, :, None] * g[:, None, :]
    nr = 10 if with_eq else 9
    W = np.zeros((m, nr, 6))
    st = 1.0 / (np.sqrt(2.0) * SIGMA_T)
    for a in range(3):
        for b in range(3):
            for k, (c, d) in enumerate(HPAIRS):
                w = P[:, a, c] * P[:, d, b]
                if c != d:
                    w = w + P[:, a, d] * P[:, c, b]
                W[:, 3 * a + b, k] = st * w
    if with_eq:
        se = np.sqrt(W_EQ)
        for k, (c, d) in enumerate(HPAIRS):
            W[:, 9, k] = se * ((1.0 - 2 * g[:, c] ** 2) if c == d else -4.0 * g[:, c] * g[:, d])
    return W


def hessian_free(om: TL.Omega, rows_ijk: np.ndarray, vox: np.ndarray, fixed: np.ndarray,
                 xfix: np.ndarray) -> tuple[sp.csr_matrix, np.ndarray]:
    """The 6 entries of H (HPAIRS order, stacked: row k·m + r) by second
    differences over the free unknowns, and the constant from the fixed ones
    (the same as patch_tau_lib.split of the stacked matrix, assembled without
    the full matrix)."""
    m = len(rows_ijk)
    fmap = -np.ones(om.n, np.int64)
    fmap[~fixed] = np.arange(int((~fixed).sum()))
    R, C, V = [], [], []
    const = np.zeros(6 * m)
    me = np.arange(m)
    for k, (a, b) in enumerate(HPAIRS):
        if a == b:
            e = [0, 0, 0]
            e[a] = 1
            h2 = vox[a] ** 2
            terms = [(tuple(e), 1 / h2), ((0, 0, 0), -2 / h2), (tuple(-x for x in e), 1 / h2)]
        else:
            w = 1.0 / (4 * vox[a] * vox[b])
            terms = []
            for sa, sb, sg in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
                o = [0, 0, 0]
                o[a], o[b] = sa, sb
                terms.append((tuple(o), sg * w))
        for off, wt in terms:
            j = om.idx[tuple((rows_ijk + np.asarray(off)).T)]
            if np.any(j < 0):
                raise AssertionError("a Hessian stencil voxel outside Ω")
            fx = fixed[j]
            const[k * m + me[fx]] += wt * xfix[j[fx]]
            R.append((k * m + me[~fx]).astype(np.int32))
            C.append(fmap[j[~fx]].astype(np.int32))
            V.append(np.full(int((~fx).sum()), wt))
    nf = int((~fixed).sum())
    H = sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(6 * m, nf))
    return H, const


class Problem:
    """The assembled residuals of D2 on one grid (independent of ĝ₀ except
    the pull's right-hand side and the second-order weights)."""

    def __init__(self, D: Data, name: str = "") -> None:
        t0 = time.time()
        self.D = D
        om, phi, vox = D.om, D.phi, np.asarray(D.vox, np.float64)
        n = om.n
        self.fixed = om.d0 < FIX_MM
        self.xfix = np.where(self.fixed, -om.d0, 0.0)
        self.free = ~self.fixed
        nf = int(self.free.sum())
        sp_ = 1.0 / (np.sqrt(2.0) * SIGMA_P)
        # ---- pull: interior edges
        Ri, Ci, Vi, self.e_int = [], [], [], []
        r = 0
        for a in range(3):
            nb = om.ijk.copy()
            nb[:, a] += 1
            ok = nb[:, a] < phi.shape[a]
            j = np.full(n, -1)
            j[ok] = om.idx[tuple(nb[ok].T)]
            i_ = np.nonzero(j >= 0)[0]
            j_ = j[i_]
            rr = np.arange(r, r + len(i_))
            Ri += [rr, rr]
            Ci += [j_, i_]
            Vi += [np.full(len(i_), sp_ / vox[a]), np.full(len(i_), -sp_ / vox[a])]
            self.e_int.append((a, i_, j_, rr))
            r += len(i_)
        # ---- pull: edges to the outside of the surface
        self.e_bnd = []
        for a in range(3):
            for d in (-1, 1):
                th = PL.crossing_theta(phi, a, d)[tuple(om.ijk.T)]
                i_ = np.nonzero(np.isfinite(th))[0]
                t = th[i_]
                rr = np.arange(r, r + len(i_))
                Ri.append(rr)
                Ci.append(i_)
                Vi.append(sp_ * np.sqrt(t) * (-1.0 / (t * vox[a])))
                self.e_bnd.append((a, d, i_, np.sqrt(t) * sp_, rr))
                r += len(i_)
        self.n_pull = r
        Ap = sp.csr_matrix((np.concatenate(Vi), (np.concatenate(Ri), np.concatenate(Ci))), shape=(r, n))
        self.Ap, self.cp = TL.split(Ap, self.fixed, self.xfix)
        del Ap
        # ---- alignment
        self.st = TL.gradient_matrices(phi, om, vox)
        allv = np.all([s.valid for s in self.st], axis=0)
        has = (D.coh > 0) & (np.linalg.norm(D.nhat, axis=1) > 0)
        sel = np.nonzero(has & allv)[0]
        self.align_rows = len(sel)
        self.align_dropped = int((has & ~allv).sum())
        if len(sel):
            w = np.sqrt(KAPPA * D.coh[sel])
            nn = D.nhat[sel]
            Ds = [s.D[sel] for s in self.st]
            blocks = []
            for a in range(3):
                M = None
                for b in range(3):
                    coef = w * ((1.0 if a == b else 0.0) - nn[:, a] * nn[:, b])
                    term = sp.diags(coef) @ Ds[b]
                    M = term if M is None else M + term
                blocks.append(M)
            Al = sp.vstack(blocks).tocsr()
            self.Al, self.cal = TL.split(Al, self.fixed, self.xfix)
            del Al, Ds, blocks
        else:
            self.Al, self.cal = sp.csr_matrix((0, nf)), np.zeros(0)
        # ---- second order
        full = ndi.binary_erosion(om.mask, structure=np.ones((3, 3, 3), bool), border_value=0)
        self.s2 = np.nonzero(full[tuple(om.ijk.T)])[0]
        self.m = len(self.s2)
        self.left_out = int(n - self.m)
        if self.m:
            self.Hf, self.hc = hessian_free(om, om.ijk[self.s2], vox, self.fixed, self.xfix)
            self.HfT = self.Hf.T.tocsr()
        else:
            self.Hf = None
        # ---- first-order normal matrix and preconditioner
        self.Np = (self.Ap.T @ self.Ap).tocsr()
        self.N1 = (self.Np + self.Al.T @ self.Al).tocsr() if self.align_rows else self.Np
        ncomp, lab = connected_components(self.Np, directed=False)
        diag_excess = np.asarray(self.Np.sum(axis=1)).ravel()  # > 0 where an edge to the surface / a fixed voxel
        anchored = np.zeros(ncomp, bool)
        anchored[np.unique(lab[np.abs(diag_excess) > 1e-12])] = True
        self.components = int(ncomp)
        self.unanchored = int((~anchored).sum())
        t1 = time.time()
        self.ml = pyamg.smoothed_aggregation_solver(self.Np, symmetry="symmetric", smooth=_SMOOTH)
        self.M = self.ml.aspreconditioner(cycle="V")
        self.amg_seconds = round(time.time() - t1, 2)
        self.nf = nf
        self.build_seconds = round(time.time() - t0, 2)
        log(f"{name} problem: n {n}, free {nf}, fixed {int(self.fixed.sum())}, pull rows {self.n_pull}, "
            f"align rows {3 * self.align_rows}, second-order voxels {self.m}, left out {self.left_out}, "
            f"components {self.components} (unanchored {self.unanchored}), build {self.build_seconds} s")

    # ---------------------------------------------------------------- counts

    def counts(self) -> dict[str, Any]:
        def b(M: sp.spmatrix | None) -> int:
            return 0 if M is None else int(M.nnz) * 12
        return dict(
            OmegaVoxels=self.D.om.n, FreeUnknowns=self.nf, FixedVoxels=int(self.fixed.sum()),
            PullRows=self.n_pull, AlignVoxels=self.align_rows, AlignRows=3 * self.align_rows,
            AlignLeftOutNoDerivative=self.align_dropped,
            SecondOrderVoxels=self.m, LeftOutOfSecondOrder=self.left_out,
            PullComponents=self.components, PullUnanchoredComponents=self.unanchored,
            NnzBytes=dict(Pull=b(self.Ap), Align=b(self.Al), Hessian=b(self.Hf), HessianT=b(self.Hf),
                          N1=b(self.N1), Np=b(self.Np) if self.N1 is not self.Np else 0,
                          WtW=self.m * 36 * 8,
                          AMG=int(sum(lv.A.nnz * 12 for lv in self.ml.levels))),
            AMG=dict(Levels=len(self.ml.levels), OperatorComplexity=round(float(self.ml.operator_complexity()), 3),
                     Seconds=self.amg_seconds),
            BuildSeconds=self.build_seconds,
        )

    # ---------------------------------------------------------------- the pull's right-hand side

    def pull_rhs(self, g: np.ndarray) -> tuple[np.ndarray, int]:
        bp = np.zeros(self.n_pull)
        zero_mid = 0
        sp_ = 1.0 / (np.sqrt(2.0) * SIGMA_P)
        for a, i_, j_, rr in self.e_int:
            gm, ok = unit(g[i_] + g[j_])
            zero_mid += int((~ok).sum())
            bp[rr] = sp_ * gm[:, a]
        for a, d, i_, wt, rr in self.e_bnd:
            bp[rr] = wt * d * g[i_, a]
        return bp, zero_mid

    # ---------------------------------------------------------------- one solve

    def solve(self, g: np.ndarray, x0: np.ndarray, terms: tuple[str, ...]) -> tuple[np.ndarray, dict[str, Any]]:
        t0 = time.time()
        so = "smooth" in terms
        eq = "equal" in terms
        bp, zero_mid = self.pull_rhs(g)
        rhs = self.Ap.T @ (bp - self.cp)
        if self.align_rows:
            rhs -= self.Al.T @ self.cal
        WtW = None
        if so and self.m:
            WtW = np.empty((self.m, 6, 6))
            for a0 in range(0, self.m, CHUNK):
                W = second_order_weights(g[self.s2[a0:a0 + CHUNK]], eq)
                WtW[a0:a0 + CHUNK] = np.einsum("mrk,mrl->mkl", W, W)
            del W
            hcm = self.hc.reshape(6, self.m).T
            rhs -= self.HfT @ (WtW @ hcm[:, :, None])[:, :, 0].T.ravel()
        m = self.m
        N1, HfT, Hf = self.N1, self.HfT if so and m else None, self.Hf

        def mv(v: np.ndarray) -> np.ndarray:
            y = N1 @ v
            if WtW is not None:
                h = (Hf @ v).reshape(6, m).T
                y += HfT @ (WtW @ h[:, :, None])[:, :, 0].T.ravel()
            return y

        A = LinearOperator((self.nf, self.nf), matvec=mv, dtype=np.float64)
        it = [0]

        def cb(_: np.ndarray) -> None:
            it[0] += 1

        xs, info = cg(A, rhs, x0=x0[self.free], rtol=CG_RTOL, atol=0.0, maxiter=MAXITER, M=self.M, callback=cb)
        rel = float(np.linalg.norm(mv(xs) - rhs) / max(np.linalg.norm(rhs), 1e-300))
        x = self.xfix.copy()
        x[self.free] = xs
        # each term's squared residual
        sq = {"pull": float(np.sum((self.Ap @ xs + self.cp - bp) ** 2))}
        if self.align_rows:
            sq["align"] = float(np.sum((self.Al @ xs + self.cal) ** 2))
        if so and m:
            h = (Hf @ xs + self.hc).reshape(6, m).T
            ssm = seq = 0.0
            for a0 in range(0, m, CHUNK):
                W = second_order_weights(g[self.s2[a0:a0 + CHUNK]], eq)
                R = np.einsum("mrk,mk->mr", W, h[a0:a0 + CHUNK])
                ssm += float(np.sum(R[:, :9] ** 2))
                if eq:
                    seq += float(np.sum(R[:, 9] ** 2))
            sq["smooth"] = ssm
            if eq:
                sq["equal"] = seq
        tot = sum(sq.values())
        info_d = dict(CGIterations=it[0], CGInfo=int(info), Converged=bool(info == 0),
                      RelativeResidual=rel, TotalSquared=tot,
                      Squared=sq, Shares={k: (v / tot if tot > 0 else float("nan")) for k, v in sq.items()},
                      ZeroMidpointG=zero_mid, Seconds=round(time.time() - t0, 2))
        return x, info_d

    # ---------------------------------------------------------------- ĝ₀ from τ

    def unit_gradient(self, x: np.ndarray, g_prev: np.ndarray) -> tuple[np.ndarray, int]:
        gr = TL.gradient(x, self.st)
        gu, ok = unit(gr)
        out = np.where(ok[:, None], gu, g_prev)
        return out, int((~ok).sum())


# ------------------------------------------------------------------ the stages

def run_stages(P: Problem, x_start: np.ndarray, g_start: np.ndarray,
               on_solve: Callable[[str, int, np.ndarray], None] | None = None,
               check: Callable[[np.ndarray], dict] | None = None,
               stages: tuple[str, ...] = STAGES,
               ) -> dict[str, dict[str, Any]]:
    """D2a → D2b → D2c, SOLVES solves each; ĝ₀ lagged between solves. Returns
    per stage {"Solves": [...], "x": final τ (n,)}."""
    x, g = x_start.copy(), g_start.copy()
    out: dict[str, dict[str, Any]] = {}
    for s in stages:
        rows = []
        for k in range(1, SOLVES + 1):
            xn, info = P.solve(g, x, STAGE_TERMS[s])
            dx = np.abs(xn - x)[P.free]
            info.update(Stage=s, Solve=k, MedianAbsChange=float(np.median(dx)), MaxAbsChange=float(dx.max()),
                        LeftOutOfSecondOrder=P.left_out)
            g, nfb = P.unit_gradient(xn, g)
            info["GFallbackAfter"] = nfb
            if check is not None:
                info["Check"] = check(xn)
            x = xn
            if on_solve is not None:
                on_solve(s, k, x)
            sh = ", ".join(f"{a} {b:.4f}" for a, b in info["Shares"].items())
            log(f"D2{s} solve {k}: CG {info['CGIterations']} it (conv {info['Converged']}, rel {info['RelativeResidual']:.2e}), "
                f"shares {sh}; |Δτ| median {info['MedianAbsChange']:.4g} max {info['MaxAbsChange']:.4g} mm; "
                f"{info['Seconds']} s" + (f"; check max err {info['Check']['MaxError']:.3g}" if check else ""))
            rows.append(info)
        out[s] = {"Solves": rows, "x": x.copy()}
    return out


def table(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if k != "x"} for r in rows]


# ------------------------------------------------------------------ the memory estimate

def estimate(om: TL.Omega, coh: np.ndarray, nhat: np.ndarray) -> dict[str, Any]:
    """Bytes of the sparse matrices and arrays before assembly (12 bytes per
    nonzero; counts from Ω): pull 2 per interior edge (≤ 3 n edges) + 1 per
    surface edge; alignment ≤ 3 rows × 7 per voxel with a normal; Hessian 21
    per second-order voxel (and its transpose); N1 ≤ 25 per unknown; AMG ≈ 2 ×
    the pull's 7 per unknown; WᵀW 36 doubles per second-order voxel; W 60
    doubles per voxel of a chunk (CHUNK) during a solve; scipy's work: ~ 10 vectors of n."""
    n = om.n
    full = ndi.binary_erosion(om.mask, structure=np.ones((3, 3, 3), bool), border_value=0)
    m = int(full.sum())
    na = int(((coh > 0) & (np.linalg.norm(nhat, axis=1) > 0)).sum())
    b = dict(Pull=(6 * n + n) * 12, Align=na * 21 * 12, Hessian=2 * m * 21 * 12, N1=25 * n * 12,
             AMG=2 * 7 * n * 12, WtW=m * 36 * 8, W=CHUNK * 60 * 8 * 2, Vectors=10 * n * 8 + 6 * m * 8 * 3)
    # assembly peak: COO triples of the Hessian (3 arrays) + the split's csc copy
    b["AssemblyTransient"] = m * 21 * (4 + 4 + 8) * 2
    tot = sum(b.values())
    return {"OmegaVoxels": n, "SecondOrderVoxels": m, "AlignVoxels": na,
            "Bytes": b, "TotalGB": round(tot / 2**30, 2)}


# ------------------------------------------------------------------ code checks

def code_checks(vox: np.ndarray) -> list[dict]:
    shape = (CHECK_N,) * 3
    vox = np.asarray(vox, np.float64)
    mid = (np.array(shape) - 1) / 2.0 * vox
    lo_face = -0.5 * vox
    hi_face = (np.array(shape) - 0.5) * vox
    fm = PL.face_mask(shape, vox)
    out = []
    for name, normal in (("plane straight", (1.0, 0.0, 0.0)), ("plane oblique", OBLIQUE)):
        t0 = time.time()
        nrm = np.asarray(normal, np.float64)
        nrm = nrm / np.linalg.norm(nrm)
        phi = PL.plane_field(shape, vox, nrm, mid)
        surf = TL.synthetic_surface(phi, vox)
        om = TL.omega(surf, vox)
        x_mm = om.ijk * vox
        exact = (x_mm - mid) @ nrm
        foot = x_mm - exact[:, None] * nrm
        sel = fm[tuple(om.ijk.T)] & np.all((foot - lo_face >= PL.FACE_MM) & (hi_face - foot >= PL.FACE_MM), axis=1)
        D = Data(phi, om, vox, np.zeros((om.n, 3)), np.zeros(om.n))
        P = Problem(D, name)

        def chk(x: np.ndarray) -> dict:
            err = np.abs(-x - exact)[sel]
            mx = float(err.max())
            return {"MaxError": mx, "MeanError": float(err.mean()), "Compared": int(sel.sum()),
                    "Passed": bool(mx <= CHECK_TOL)}

        res = run_stages(P, -om.d0, om.g, check=chk)
        stages = {s: [{k: r[k] for k in ("Solve", "CGIterations", "Converged", "MedianAbsChange", "MaxAbsChange", "Check")}
                      for r in res[s]["Solves"]] for s in STAGES}
        final = {s: res[s]["Solves"][-1]["Check"] for s in STAGES}
        out.append({"Name": name, "Normal": nrm.tolist(), "Grid": CHECK_N, "Tolerance": CHECK_TOL,
                    "D0MaxError": float(np.abs(om.d0 - exact)[sel].max()),
                    "Counts": P.counts(), "Stages": stages,
                    "Passed": bool(all(f["Passed"] for f in final.values())),
                    "Seconds": round(time.time() - t0, 2)})
        log(f"check {name}: " + ", ".join(f"D2{s} max err {final[s]['MaxError']:.3g} mm" for s in STAGES)
            + f" -> {'passed' if out[-1]['Passed'] else 'FAILED'}")
    return out


# ------------------------------------------------------------------ inputs

def orient_cache(out_root: Path, box_name: str, dilate_mm: float = TL.DILATE_MM, omega: bool = False) -> Path:
    name = TL.orient_variant(dilate_mm, omega)[1]
    if omega:
        return Path(out_root) / name
    return Path(out_root).parent.parent / box_name / name


def data_on_omega(om: TL.Omega, n_grid: np.ndarray, c_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nh = np.asarray(n_grid[tuple(om.ijk.T)], np.float64)
    cc = np.asarray(c_grid[tuple(om.ijk.T)], np.float64)
    return nh, cc


def write_stage(out: Path, s: str, k: int, x: np.ndarray, om: TL.Omega, save: Callable[[Path, np.ndarray], Any]) -> None:
    save(Path(out) / f"tau_stage-{s}_solve-{k}.nii.gz", om.to_grid(x).astype(np.float32))


def settings() -> dict[str, Any]:
    return dict(Kappa=KAPPA, SigmaP=SIGMA_P, SigmaT=SIGMA_T, WEq=W_EQ, WEqNote="0.569 / (2 · 1 mm²)",
                FixMM=FIX_MM, CGRtol=CG_RTOL, MaxIter=MAXITER, Solves=SOLVES, StageTerms=STAGE_TERMS,
                Preconditioner="pyamg smoothed_aggregation_solver(symmetric, jacobi ω 4/3) on A_pᵀA_p, one V-cycle",
                MixedStencil="H_ab = [τ(+a+b) − τ(+a−b) − τ(−a+b) + τ(−a−b)] / (4 h_a h_b)",
                SecondOrderDomain="Ω voxels whose 3×3×3 stencil (27 voxels) is in Ω")


# ------------------------------------------------------------------ main modes

def mode_stages(args: argparse.Namespace, box: PL.PatchBox, surf: TL.Surf, om: TL.Omega,
                nh: np.ndarray, cc: np.ndarray, est: dict, axes: str) -> None:
    box_name = Path(args.box_dir).name
    checks = code_checks(box.vox)
    P = Problem(Data(surf.phi, om, box.vox, nh, cc), box_name)
    sx = args.suffix
    stages = tuple(args.stages)
    figs: dict[str, dict[str, np.ndarray]] = {s: {} for s in stages}

    def on_solve(s: str, k: int, x: np.ndarray) -> None:
        d = Path(args.out_root) / f"D2{s}{sx}"
        write_stage(d, s, k, x, om, box.save)
        figs[s][f"D2{s}{sx} solve {k}"] = om.to_grid(x)

    res = run_stages(P, -om.d0, om.g, on_solve=on_solve, stages=stages)
    for s in stages:
        d = Path(args.out_root) / f"D2{s}{sx}"
        run = PL.Run(d, settings())
        run.t0 = T_START  # Seconds: the whole run (all stages and the checks)
        run.rec["Settings"]["Terms"] = STAGE_TERMS[s]
        run.rec["Orient"] = args.orient_note
        run.rec["Start"] = "D0 (τ = −D0, ĝ_D0)" if s == "a" else f"D2{chr(ord(s) - 1)}'s last solve and its unit gradient"
        run.rec["Axes"] = axes
        run.rec["OmegaSource"] = args.omega_source
        run.rec["MemoryEstimate"] = est
        run.rec["CodeChecks"] = checks
        run.count(**P.counts())
        run.rec["Solves"] = table(res[s]["Solves"])
        TL.write_field(d, TL.TAU, om.to_grid(res[s]["x"]), box)
        fig = Path(args.fig_dir) / f"D2{s}{sx}-{box_name}.png"
        TL.level_figure(box, figs[s], surf.phi, fig,
                        title=f"D2{s}{sx} ({box_name}): solves 1–3, τ level lines every 0.25 (a.u.), surface cyan")
        run.count(Figure=str(fig))
        run.done()


def mode_from_d1(args: argparse.Namespace, box: PL.PatchBox, surf: TL.Surf, om: TL.Omega,
                 nh: np.ndarray, cc: np.ndarray, est: dict, axes: str) -> None:
    box_name = Path(args.box_dir).name
    d = Path(args.out_root) / f"D2c-fromD1{args.suffix}"
    run = PL.Run(d, settings())
    run.rec["Orient"] = args.orient_note
    run.t0 = T_START
    run.rec["Axes"] = axes
    run.rec["OmegaSource"] = args.omega_source
    run.rec["MemoryEstimate"] = est
    run.rec["Start"] = f"D1: {args.start}"
    t1 = PL.load_nifti(Path(args.start), np.float64)[tuple(om.ijk.T)]
    P = Problem(Data(surf.phi, om, box.vox, nh, cc), box_name + " fromD1")
    nan1 = ~np.isfinite(t1)
    x0 = np.where(nan1, -om.d0, t1)
    x0[P.fixed] = P.xfix[P.fixed]
    g0, nfb = P.unit_gradient(x0, om.g)
    run.count(D1NaNInOmega=int(nan1.sum()), D1GFallbackToD0=nfb,
              D1MinusD0AtFixed=pct((t1 + om.d0)[P.fixed & ~nan1]))
    figs: dict[str, dict[str, np.ndarray]] = {s: {} for s in STAGES}

    def on_solve(s: str, k: int, x: np.ndarray) -> None:
        write_stage(d, s, k, x, om, box.save)
        figs[s][f"fromD1 D2{s} solve {k}"] = om.to_grid(x)

    res = run_stages(P, x0, g0, on_solve=on_solve)
    run.count(**P.counts())
    run.rec["Solves"] = {s: table(res[s]["Solves"]) for s in STAGES}
    TL.write_field(d, TL.TAU, om.to_grid(res["c"]["x"]), box)
    xc = res["c"]["x"]
    # the fromD1 result against the D0-started D2c, if it is there
    ref = Path(args.out_root) / "D2c" / TL.TAU
    if ref.exists():
        r = PL.load_nifti(ref, np.float64)[tuple(om.ijk.T)]
        patch = PL.patch_mask(box)[tuple(om.ijk.T)]
        dd = (xc - r)
        run.count(FromD1MinusD2c=pct(dd[np.isfinite(dd)]), FromD1MinusD2cInPatch=pct(dd[patch & np.isfinite(dd)]))
    for s in STAGES:
        fig = Path(args.fig_dir) / f"D2c-fromD1-{box_name}-{s}.png"
        TL.level_figure(box, figs[s], surf.phi, fig,
                        title=f"D2 from D1 ({box_name}), stage {s}: solves 1–3, τ level lines every 0.25 (a.u.)")
        run.rec.setdefault("Figures", []).append(str(fig))
    run.done()


def small_box(box: PL.PatchBox) -> tuple[PL.PatchBox, tuple[slice, ...]]:
    c = box.centre
    lo = np.maximum(c - SMALL_HALF, 0)
    hi = np.minimum(c + SMALL_HALF + 1, box.shape)
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    aff = box.affine.copy()
    aff[:3, 3] = box.to_mm(lo)
    sb = dataclasses.replace(box, lo=box.lo + lo, affine=aff, dseg=box.dseg[sl], echoes=box.echoes[(slice(None),) + sl],
                             tissue=box.tissue[sl], cortex=box.cortex[sl], wm=box.wm[sl])
    return sb, sl


def surf_from_phi(phi: np.ndarray, affine: np.ndarray) -> TL.Surf:
    V, F = marching_tetrahedra(np.asarray(phi, np.float64), 0.0)
    A = affine[:3, :3].astype(np.float64)
    b = affine[:3, 3].astype(np.float64)
    return TL.Surf(np.asarray(phi, np.float32), V, V @ A.T + b, np.asarray(F, np.int64), A, b)


def fine_data(sb: PL.PatchBox, phi_s: np.ndarray, n_s: np.ndarray, c_s: np.ndarray
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """φ, n̂, c on the fine grid (nodes at coarse coordinates m/2, m < FINE_N):
    φ and c trilinear; n̂ the principal eigenvector of the trilinear n̂n̂ᵀ
    (c = 0 where that tensor is 0). Returns φ, n̂, c, the fine affine, the
    fine voxel size."""
    vox_f = sb.vox / 2.0
    aff_f = sb.affine.copy()
    aff_f[:3, :3] = sb.affine[:3, :3] / 2.0
    co = np.stack(np.meshgrid(*[np.arange(FINE_N) / 2.0] * 3, indexing="ij"), -1)
    phi_f = PL.sample(phi_s, co).astype(np.float32)
    c_f = PL.sample(c_s, co)
    T = np.zeros(phi_f.shape + (6,))
    for k, (a, b) in enumerate(HPAIRS):
        T[..., k] = PL.sample(n_s[..., a].astype(np.float64) * n_s[..., b], co)
    del co
    n_f = np.zeros(phi_f.shape + (3,))
    M = np.zeros(phi_f.shape + (3, 3))
    for k, (a, b) in enumerate(HPAIRS):
        M[..., a, b] = T[..., k]
        M[..., b, a] = T[..., k]
    del T
    flat = M.reshape(-1, 3, 3)
    nf = n_f.reshape(-1, 3)
    has = np.abs(flat).sum((1, 2)) > 0
    idx = np.nonzero(has)[0]
    for a0 in range(0, len(idx), 2_000_000):
        ii = idx[a0:a0 + 2_000_000]
        w, v = np.linalg.eigh(flat[ii])
        nf[ii] = v[:, :, -1]
    del M, flat
    c_f = np.where(has.reshape(phi_f.shape), c_f, 0.0)
    return phi_f, n_f, c_f, aff_f, vox_f


def sb_est_only(args: argparse.Namespace, sb: PL.PatchBox, phi_s: np.ndarray, n_s: np.ndarray,
                c_s: np.ndarray) -> None:
    phi_f, n_f, c_f, aff_f, vox_f = fine_data(sb, phi_s, n_s, c_s)
    om_f = TL.omega(surf_from_phi(phi_f, aff_f), vox_f)
    nh_f, cc_f = data_on_omega(om_f, n_f, c_f)
    log(f"grid fine: estimate {estimate(om_f, cc_f, nh_f)}")


def mode_grid(args: argparse.Namespace, box: PL.PatchBox, phi: np.ndarray, n_grid: np.ndarray,
              c_grid: np.ndarray, axes: str) -> None:
    box_name = Path(args.box_dir).name
    root = Path(args.out_root) / "D2-grid"
    run = PL.Run(root, settings())
    run.t0 = T_START
    run.rec["Axes"] = axes
    sb, sl = small_box(box)
    patch = PL.patch_mask(box)[sl]
    phi_s = np.asarray(phi[sl], np.float32)
    n_s, c_s = n_grid[sl], c_grid[sl]
    run.count(SmallShape=list(sb.shape), SmallLo=sb.lo.tolist(), PatchVoxelsInSmall=int(patch.sum()),
              PatchVoxelsTotal=int(PL.patch_mask(box).sum()))
    results = {}
    # ---- voxel grid
    t0 = time.time()
    surf_v = surf_from_phi(phi_s, sb.affine)
    om_v = TL.omega(surf_v, sb.vox)
    nh, cc = data_on_omega(om_v, n_s, c_s)
    est_v = estimate(om_v, cc, nh)
    log(f"grid voxel: estimate {est_v}")
    if args.estimate_only:
        sb_est_only(args, sb, phi_s, n_s, c_s)
        return
    Pv = Problem(Data(phi_s, om_v, sb.vox, nh, cc), "grid voxel")

    def on_v(s: str, k: int, x: np.ndarray) -> None:
        write_stage(root / "voxel", s, k, x, om_v, sb.save)

    rv = run_stages(Pv, -om_v.d0, om_v.g, on_solve=on_v)
    tau_v = om_v.to_grid(rv["c"]["x"])
    TL.write_field(root / "voxel", TL.TAU, tau_v, sb)
    results["voxel"] = dict(Counts=Pv.counts(), MemoryEstimate=est_v,
                            Solves={s: table(rv[s]["Solves"]) for s in STAGES}, Seconds=round(time.time() - t0, 2))
    del Pv
    # ---- fine grid
    t0 = time.time()
    phi_f, n_f, c_f, aff_f, vox_f = fine_data(sb, phi_s, n_s, c_s)
    surf_f = surf_from_phi(phi_f, aff_f)
    om_f = TL.omega(surf_f, vox_f)
    nh_f, cc_f = data_on_omega(om_f, n_f, c_f)
    del n_f
    est_f = estimate(om_f, cc_f, nh_f)
    log(f"grid fine: estimate {est_f}")
    if est_f["TotalGB"] > args.mem_limit_gb:
        run.rec["Results"] = results
        run.note(f"fine grid not run: estimate {est_f['TotalGB']} GB > {args.mem_limit_gb} GB")
        run.rec["FineEstimate"] = est_f
        run.done()
        return
    Pf = Problem(Data(phi_f, om_f, vox_f, nh_f, cc_f), "grid fine")

    def save_f(p: Path, a: np.ndarray) -> None:
        PL.save_nifti(p, a, aff_f)

    def on_f(s: str, k: int, x: np.ndarray) -> None:
        write_stage(root / "fine", s, k, x, om_f, save_f)

    rf = run_stages(Pf, -om_f.d0, om_f.g, on_solve=on_f)
    tau_f = om_f.to_grid(rf["c"]["x"])
    save_f(root / "fine" / TL.TAU, tau_f.astype(np.float32))
    results["fine"] = dict(Counts=Pf.counts(), MemoryEstimate=est_f,
                           Solves={s: table(rf[s]["Solves"]) for s in STAGES}, Seconds=round(time.time() - t0, 2))
    del Pf
    # ---- the difference at the coarse voxel centres (fine nodes 2k)
    nc = FINE_N // 2
    tv = tau_v[:nc, :nc, :nc]
    tf = tau_f[::2, ::2, ::2]
    pm = patch[:nc, :nc, :nc]
    both = np.isfinite(tv) & np.isfinite(tf)
    diff = (tf - tv)[pm & both]
    results["Difference"] = dict(Definition="fine τ at node 2k minus voxel τ at voxel k, patch voxels, k < 112",
                                 PatchCompared=int(diff.size), PatchNotCompared=int((pm & ~both).sum()),
                                 Signed=pct(diff), Abs=pct(np.abs(diff)),
                                 AllOmegaAbs=pct(np.abs((tf - tv)[both])))
    log(f"grid difference in patch: |Δ| {results['Difference']['Abs']}")
    run.rec["Results"] = results
    tf_on_coarse = np.full(sb.shape, np.nan)
    tf_on_coarse[:nc, :nc, :nc] = tf
    fig = Path(args.fig_dir) / f"D2-grid-{box_name}.png"
    TL.level_figure(sb, {"D2c voxel grid": tau_v, "D2c fine grid (at voxel centres)": tf_on_coarse}, phi_s, fig, patch=patch,
                    title=f"D2c grid check ({box_name}, small box): τ level lines every 0.25 (a.u.), surface cyan")
    run.count(Figure=str(fig))
    run.done()


def omega_cached(surf: TL.Surf, box: PL.PatchBox, out_root: Path) -> tuple[TL.Omega, str]:
    """Ω from D0's g_d0.npz in OUT_ROOT/D0 (written by patch_tau_d0.py from
    the same patch_tau_lib.omega on the same surface) when it is there and its
    box lo matches; ĝ_D0 recomputed in float64 from the stored closest points
    exactly as omega does. Otherwise patch_tau_lib.omega."""
    p = Path(out_root) / "D0" / "g_d0.npz"
    if p.exists():
        z = np.load(p)
        if np.array_equal(z["lo"], box.lo):
            ijk = z["ijk"].astype(np.int64)
            Q = np.asarray(z["Q"], np.float64)
            mask = np.zeros(surf.phi.shape, bool)
            mask[tuple(ijk.T)] = True
            idx = -np.ones(mask.shape, np.int64)
            idx[tuple(ijk.T)] = np.arange(len(ijk))
            dmm = (surf.to_vox(Q) - ijk) * np.asarray(box.vox)
            nrm = np.linalg.norm(dmm, axis=1, keepdims=True)
            g = np.divide(dmm, nrm, out=np.zeros_like(dmm), where=nrm > 0)
            om = TL.Omega(mask, idx, ijk, np.asarray(z["d0"], np.float64), Q, g, np.asarray(z["face"]))
            return om, f"read from {p}"
    return TL.omega(surf, box.vox), "patch_tau_lib.omega"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("box_dir")
    ap.add_argument("surface_dir")
    ap.add_argument("noise")
    ap.add_argument("out_root")
    ap.add_argument("fig_dir")
    ap.add_argument("--start", default=None)
    ap.add_argument("--grid-check", action="store_true")
    ap.add_argument("--checks-only", action="store_true")
    ap.add_argument("--estimate-only", action="store_true")
    ap.add_argument("--orient-dilate-mm", type=float, default=TL.DILATE_MM,
                    help="the data normal's mask: the cortex label dilated by this (default %(default)s mm)")
    ap.add_argument("--orient-omega", action="store_true",
                    help="the data normal's mask: the tissue of Ω (no label)")
    ap.add_argument("--stages", default="".join(STAGES), help="stages to run, in order (default %(default)s)")
    ap.add_argument("--mem-limit-gb", type=float, default=MEM_LIMIT_GB,
                    help="skip a grid whose memory estimate exceeds this (default %(default)s)")
    args = ap.parse_args()
    box_name = Path(args.box_dir).name
    box = PL.load_box(Path(args.box_dir))
    axes = check_affine(box.affine)
    log(f"box {box_name} {box.shape}, vox {box.vox}, {axes}")
    if args.checks_only:
        run = PL.Run(Path(args.out_root) / "D2-checks", settings())
        run.rec["CodeChecks"] = code_checks(box.vox)
        run.done()
        return
    surf = TL.load_surface(Path(args.surface_dir), box)
    if args.stages and (set(args.stages) - set(STAGES) or "".join(sorted(args.stages)) != args.stages
                        or args.stages[0] != "a"):
        raise SystemExit(f"--stages {args.stages!r}: a prefix of abc in order, from a")
    if (args.orient_omega or abs(args.orient_dilate_mm - TL.DILATE_MM) > 1e-9) and args.grid_check:
        raise SystemExit("the grid check runs with the default data normal only")
    args.suffix = TL.orient_variant(args.orient_dilate_mm, args.orient_omega)[0]
    t0 = time.time()
    om, om_src = omega_cached(surf, box, Path(args.out_root))
    om_s = time.time() - t0
    cache = orient_cache(Path(args.out_root), box_name, args.orient_dilate_mm, args.orient_omega)
    t0 = time.time()
    n_grid, c_grid = TL.data_normal(box, Path(args.noise), cache, dilate_mm=args.orient_dilate_mm,
                                    mask=om.mask if args.orient_omega else None)
    args.orient_note = {"Mask": "tissue of Ω (no label)" if args.orient_omega
                        else f"cortex label dilated {args.orient_dilate_mm} mm",
                        "Cache": str(cache), "Seconds": round(time.time() - t0, 2), "Suffix": args.suffix}
    log(f"data normal ({args.orient_note['Mask']}): {int((c_grid > 0).sum())} voxels with c > 0")
    if args.grid_check:
        mode_grid(args, box, surf.phi, n_grid, c_grid, axes)
        return
    args.omega_source = om_src
    log(f"Ω: {om.n} voxels ({om_s:.1f} s), {om_src}")
    nh, cc = data_on_omega(om, n_grid, c_grid)
    est = estimate(om, cc, nh)
    log(f"memory estimate: {json.dumps(est)}")
    if args.estimate_only:
        return
    if est["TotalGB"] > args.mem_limit_gb:
        raise SystemExit(f"estimate {est['TotalGB']} GB > {args.mem_limit_gb} GB: not run")
    if args.start:
        mode_from_d1(args, box, surf, om, nh, cc, est, axes)
    else:
        mode_stages(args, box, surf, om, nh, cc, est, axes)


if __name__ == "__main__":
    main()
