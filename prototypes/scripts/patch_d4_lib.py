"""Work item 5 of docs/plans/patch-outside-in.md (D4: τ as a field, with
contrast compared between places): what D4's scripts share.

This file has the parts that the opening checks need (no solver): for the
first data form the domain, the features on the grid, the local profiles and
the raw step; for the second form (described at its sections below) the
domain round D0's columns, the gradient-line profiles and the pairs. Then
the second form's rows and one least-squares solve for δ.

- Domain: the voxels where the start field is finite (Ω, inside the
  surface) with 0 ≤ −τ_start ≤ END_DEPTH. No label.
- Features (FEATURE_ECHOES, 0-based echoes 1 and 2): log echo divided by its
  SD over the domain's voxels. The noise variance of a feature at a voxel is
  (thermal σ of the echo / the echo's value / that SD)².
- Local profile f_x(t) (first form): the mean of a feature over the domain's
  voxels y with |y − x| ≤ RADIUS_MM (Euclidean, voxel centres, x itself
  included), by u(y) = −τ(y), on nodes every BIN from 0 with linear (hat)
  weights between nodes. It is read at u(x) linearly between its two nodes.
  Its derivative at a node is the central difference of the neighbouring
  nodes (one-sided at the first and last node), read at u(x) linearly too.
  A node with no voxel in the neighbourhood has no value; a voxel that needs
  such a node has no profile value (counted by the caller).
- Raw step (first form, no regularity): per feature (I − f_x(τ)) / f_x'(τ)
  with the weight f_x'² / σ²; over the features, the weighted mean
  Σ f' (I − f) / σ² / Σ f'² / σ² with the weight Σ f'² / σ². The derivative
  is with respect to τ (= −u).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from scipy import fft as sfft

#: the features: 0-based echo indices (echoes 1 and 2); echo 3 is never one
FEATURE_ECHOES = (0, 1)
#: the domain's depth (−τ_start), the range of D3's columns
END_DEPTH = 4.4
#: the local profile's neighbourhood (mm)
RADIUS_MM = 1.0
#: the local profile's node spacing in τ
BIN = 0.08
#: a node's summed hat weight below this is "no voxel" (FFT round-off is ~1e-9)
MIN_COUNT = 1e-6


def domain_of(tau_start: np.ndarray, end_depth: float = END_DEPTH) -> np.ndarray:
    """The solve's domain on the grid: τ_start finite and 0 ≤ −τ_start ≤ end_depth."""
    t = np.asarray(tau_start, np.float64)
    with np.errstate(invalid="ignore"):
        dom: np.ndarray = np.isfinite(t) & (-t >= 0.0) & (-t <= end_depth)
    return dom


def features(echoes: np.ndarray, dom: np.ndarray, sigma: np.ndarray,
             which: tuple[int, ...] = FEATURE_ECHOES) -> tuple[np.ndarray, np.ndarray, list[float], np.ndarray]:
    """(F, var, sds, ok): F (nf, n) the features at the domain's voxels (grid C
    order), var (nf, n) their noise variances, the SDs, and ok (n,): every
    feature echo is finite and positive at the voxel (F = 0, var = inf where
    not)."""
    E = np.asarray(echoes, np.float64)[(slice(None), *np.nonzero(dom))]
    ok = np.isfinite(E[list(which)]).all(0) & (E[list(which)] > 0).all(0)
    F = np.zeros((len(which), E.shape[1]))
    var = np.full((len(which), E.shape[1]), np.inf)
    sds = []
    for i, e in enumerate(which):
        le = np.log(np.where(ok, E[e], 1.0))
        sd = float(np.std(le[ok]))
        F[i] = np.where(ok, le / sd, 0.0)
        var[i] = np.where(ok, (float(sigma[e]) / np.where(ok, E[e], 1.0) / sd) ** 2, np.inf)
        sds.append(sd)
    return F, var, sds, ok


class Ball:
    """Sums over the voxels within radius_mm of each voxel (Euclidean, voxel
    centres), by FFT on the zero-padded grid."""

    def __init__(self, shape: tuple[int, ...], vox: np.ndarray, radius_mm: float = RADIUS_MM) -> None:
        r = [int(np.floor(radius_mm / float(v) + 1e-9)) for v in vox]
        self.shape = tuple(int(s) for s in shape)
        self.fshape = tuple(int(sfft.next_fast_len(s + 2 * ri, real=True)) for s, ri in zip(self.shape, r))
        ax = [np.arange(-ri, ri + 1) for ri in r]
        O = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
        inb = np.linalg.norm(O * np.asarray(vox, np.float64), axis=-1) <= radius_mm + 1e-9
        k = np.zeros(self.fshape)
        off = O[inb]
        k[tuple((off % np.asarray(self.fshape)).T)] = 1.0
        self.kf = sfft.rfftn(k, workers=-1)
        self.voxels = int(inb.sum())
        self.sl = tuple(slice(0, s) for s in self.shape)

    def sum(self, a: np.ndarray) -> np.ndarray:
        out: np.ndarray = sfft.irfftn(sfft.rfftn(a, self.fshape, workers=-1) * self.kf, self.fshape, workers=-1)[self.sl]
        return out


@dataclass
class Profiles:
    """The local profiles read at each domain voxel's own τ. All (nf, n) or
    (n,), the domain's voxels in grid C order. dfdtau is with respect to τ."""

    f: np.ndarray          # (nf, n) f_x(τ(x)); NaN where a needed node has no voxel
    dfdtau: np.ndarray     # (nf, n) f_x'(τ(x)); NaN likewise
    support: np.ndarray    # (n,) the summed hat weight of the two nodes round τ(x), each weighted as it is read
    nodes: np.ndarray      # (K,) the nodes' u = −τ
    node_mean: np.ndarray  # (nf, K) the mean over the voxels of `over` of f_x at each node
    node_sd: np.ndarray    # (nf, K) its SD over those voxels
    node_n: np.ndarray     # (K,) how many of those voxels have the node
    ball_voxels: int


def local_profiles(F: np.ndarray, use: np.ndarray, tau: np.ndarray, dom: np.ndarray, vox: np.ndarray,
                   over: np.ndarray | None = None, radius_mm: float = RADIUS_MM, bin_: float = BIN,
                   end_depth: float = END_DEPTH) -> Profiles:
    """The first form's profiles. F (nf, n) the features and use (n,) the
    voxels that enter a profile (a data voxel), at the domain's voxels; tau
    the current field on the grid (its u = −τ is clipped to [0, end_depth] for
    the node weights: an iterate may leave the range); over (n,): the voxels
    of the node statistics (default: use)."""
    nf, n = F.shape
    shape = dom.shape
    K = int(round(end_depth / bin_)) + 1
    pos = np.clip(-np.asarray(tau, np.float64)[dom], 0.0, end_depth) / bin_
    ball = Ball(shape, vox, radius_mm)
    over_ = use if over is None else over
    usef = use.astype(np.float64)

    def node(k: int) -> tuple[np.ndarray, np.ndarray]:
        """(cnt (n,), mean (nf, n)) of node k at the domain's voxels."""
        hat = np.clip(1.0 - np.abs(pos - k), 0.0, None) * usef
        g = np.zeros(shape)
        g[dom] = hat
        cnt = ball.sum(g)[dom]
        has = cnt > MIN_COUNT
        m = np.full((nf, n), np.nan)
        for i in range(nf):
            g[dom] = hat * F[i]
            m[i] = np.where(has, ball.sum(g)[dom] / np.where(has, cnt, 1.0), np.nan)
        return np.where(has, cnt, 0.0), m

    f = np.zeros((nf, n))
    d = np.zeros((nf, n))
    support = np.zeros(n)
    node_mean = np.full((nf, K), np.nan)
    node_sd = np.full((nf, K), np.nan)
    node_n = np.zeros(K, np.int64)

    def add(acc: np.ndarray, coef: np.ndarray, val: np.ndarray) -> None:
        nz = coef != 0
        acc[:, nz] += coef[nz] * val[:, nz]  # NaN where a needed node has no voxel

    # nodes k−1, k, k+1 in a rolling window; node k's derivative when k+1 is known
    prev: np.ndarray | None = None
    cur_c, cur = node(0)
    for k in range(K):
        nxt_c, nxt = node(k + 1) if k + 1 < K else (None, None)
        hat_x = np.clip(1.0 - np.abs(pos - k), 0.0, None)
        add(f, hat_x, cur)
        support += hat_x * cur_c
        if prev is not None and nxt is not None:
            dk = (nxt - prev) / (2.0 * bin_)
        elif nxt is not None:
            dk = (nxt - cur) / bin_
        else:
            assert prev is not None
            dk = (cur - prev) / bin_
        add(d, hat_x, dk)
        sel = over_ & np.isfinite(cur).all(0)
        node_n[k] = int(sel.sum())
        if node_n[k]:
            node_mean[:, k] = cur[:, sel].mean(1)
            node_sd[:, k] = cur[:, sel].std(1)
        prev = cur
        if nxt is not None and nxt_c is not None:
            cur_c, cur = nxt_c, nxt
    return Profiles(f, -d, support, np.arange(K) * bin_, node_mean, node_sd, node_n, ball.voxels)


@dataclass
class RawStep:
    """The first form's rows at the domain's voxels with no regularity."""

    step_f: np.ndarray   # (nf, n) (I − f) / f' per feature
    w_f: np.ndarray      # (nf, n) f'² / σ²
    num: np.ndarray      # (n,) Σ f' (I − f) / σ²
    w: np.ndarray        # (n,) Σ f'² / σ²
    step: np.ndarray     # (n,) num / w; NaN where w is 0 or a profile value is missing
    ok: np.ndarray       # (n,) the voxel has a row for every feature


def raw_step(F: np.ndarray, var: np.ndarray, use: np.ndarray, p: Profiles) -> RawStep:
    ok = use & np.isfinite(p.f).all(0) & np.isfinite(p.dfdtau).all(0)
    res = np.where(ok, F - np.nan_to_num(p.f), 0.0)
    fp = np.where(ok, np.nan_to_num(p.dfdtau), 0.0)
    w_f = fp**2 / var
    with np.errstate(invalid="ignore", divide="ignore"):
        step_f = np.where(fp != 0, res / fp, np.nan)
    num = (fp * res / var).sum(0)
    w = w_f.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        step = np.where(ok & (w > 0), num / w, np.nan)
    return RawStep(np.where(ok, step_f, np.nan), w_f, num, w, step, ok)


# ------------------------------------------------------------------ the second form's parts
#
# - Domain (the plan's D4 "Inputs"): the voxels of Ω (τ of D0 finite) whose
#   centre is within DOMAIN_MM of a sample of D0's columns from the disc
#   (patch_d3_lib.load_columns: the label-free end, the samples with a
#   position). The same for both starts. column_domain also gives each
#   voxel's nearest sample (column, sample index), for the flat map.
# - Line profiles: for each voxel x, each feature against u = −τ along the
#   gradient line of the current field through x, on the nodes u = LINE_STEP
#   j (one axis for all voxels) within LINE_HALF of u(x). A node is reached
#   from the one before it by a Newton step along ∇τ (trilinear τ and ∇τ,
#   patch_columns.voxel_gradient on the field continued two voxels outside
#   the surface), NEWTON times; it is valid if |τ − target| ≤ LINE_TOL
#   there, the three echoes are finite and positive, and the target is not
#   outside the surface (u ≥ 0). The image is read wherever the field has a
#   value (Ω), so a profile runs past the domain's edge and ends at Ω's.
#   The feature is log(trilinear echo) / SD, the SD over the domain's voxels.
# - Pairs: the face neighbours with both voxels in the domain, each once,
#   the voxel with the smaller index along the axis first.

DOMAIN_MM = 0.32
LINE_HALF = 0.8
LINE_STEP = 0.04
LINE_TOL = 0.004
NEWTON = 3


def column_domain(tau_d0: np.ndarray, xyz: np.ndarray, vox: np.ndarray, radius_mm: float = DOMAIN_MM
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mask, col, k): the domain on the grid, and for its voxels (grid C
    order) the column and sample index of the nearest sample. xyz (N, n, 3)
    the samples' box voxel coordinates (NaN where there is none)."""
    from scipy.spatial import cKDTree

    N, n = xyz.shape[:2]
    has = np.isfinite(xyz).all(-1)
    P = xyz[has].astype(np.float64) * np.asarray(vox, np.float64)
    ci, ki = np.nonzero(has)
    near = np.zeros(tau_d0.shape, bool)
    r = np.rint(xyz[has]).astype(np.int64)
    r = np.clip(r, 0, np.asarray(tau_d0.shape) - 1)
    near[tuple(r.T)] = True
    from scipy.ndimage import binary_dilation

    cand = binary_dilation(near, iterations=int(np.ceil(radius_mm / float(np.min(vox)))) + 1) & np.isfinite(tau_d0)
    ijk = np.argwhere(cand)
    d, j = cKDTree(P).query(ijk * np.asarray(vox, np.float64), distance_upper_bound=radius_mm + 1e-9)
    ok = np.isfinite(d)
    mask = np.zeros(tau_d0.shape, bool)
    mask[tuple(ijk[ok].T)] = True
    return mask, ci[j[ok]], ki[j[ok]]


def face_pairs(dom: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(pairs (P, 2) of the domain's voxel numbers (grid C order), axis (P,))."""
    idx = -np.ones(dom.shape, np.int64)
    idx[dom] = np.arange(int(dom.sum()))
    out, axs = [], []
    for a in range(3):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[a], hi[a] = slice(None, -1), slice(1, None)
        i, j = idx[tuple(lo)], idx[tuple(hi)]
        m = (i >= 0) & (j >= 0)
        out.append(np.stack([i[m], j[m]], 1))
        axs.append(np.full(int(m.sum()), a))
    return np.concatenate(out), np.concatenate(axs)


@dataclass
class Lines:
    """The gradient-line profiles of the domain's voxels on the common axis."""

    u: np.ndarray        # (n,) the nodes
    F: np.ndarray        # (nf, N, n) features, 0 where not valid
    M: np.ndarray        # (N, n) valid
    E3: np.ndarray       # (N, n) the echo that is not a feature (raw), NaN where not valid
    extra: np.ndarray    # (ne, N, n) the extra volumes read at the nodes (NaN-aware trilinear), NaN where none
    j0: np.ndarray       # (N,) the node nearest the voxel's own u
    u0: np.ndarray       # (N,) the voxel's own u
    g: np.ndarray        # (N, 3) ∇τ at the voxel (per mm, box-voxel axes)
    sds: list[float]
    not_converged: int   # nodes reached but |τ − target| > LINE_TOL


def line_profiles(tau_c: np.ndarray, echoes: np.ndarray, dom: np.ndarray, vox: np.ndarray,
                  extra: list[np.ndarray] | None = None, which: tuple[int, ...] = FEATURE_ECHOES,
                  half: float = LINE_HALF, step: float = LINE_STEP, u_max: float | None = None) -> Lines:
    """tau_c: the current field on the grid, continued outside the surface
    (NaN where it has no value). extra: volumes read along the lines too
    (NaN where they have no value; a sample needs all 8 corners)."""
    from scipy import ndimage as ndi

    import patch_columns as PC

    vx = np.asarray(vox, np.float64)
    grad = PC.voxel_gradient(tau_c)
    ijk = np.argwhere(dom).astype(np.float64)
    N = len(ijk)
    u0 = -tau_c[dom]
    j0 = np.rint(u0 / step).astype(np.int64)
    m = int(round(half / step))
    top = float(np.nanmax(u0)) + half if u_max is None else u_max
    n = int(np.floor(top / step + 1e-9)) + 1
    ex = [] if extra is None else [np.asarray(e, np.float64) for e in extra]
    exm = [np.isfinite(e).astype(np.float64) for e in ex]
    ex0 = [np.nan_to_num(e) for e in ex]
    Eraw = np.full((3, N, n), np.nan)
    X = np.full((len(ex), N, n), np.nan)
    M = np.zeros((N, n), bool)
    notconv = 0
    g0 = PC.trilinear([grad[0], grad[1], grad[2]], ijk).T / vx
    E = [np.asarray(echoes[e], np.float64) for e in range(3)]

    def to_node(p: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Newton along ∇τ to τ = target; (p, |τ − target|)."""
        for _ in range(NEWTON):
            v = PC.trilinear([tau_c, grad[0], grad[1], grad[2]], np.nan_to_num(p))
            gm = v[1:].T / vx
            with np.errstate(invalid="ignore", divide="ignore"):
                p = p + ((target - v[0]) / (gm**2).sum(1))[:, None] * gm / vx
        t = PC.trilinear([tau_c], np.nan_to_num(p))[0]
        return p, np.abs(t - target)

    for sgn in (-1, 1):
        p = ijk.copy()
        alive = np.ones(N, bool)
        for k in range(0, m + 1):
            if sgn == 1 and k == 0:
                continue
            j = j0 + sgn * k
            alive &= (j >= 0) & (j < n)
            if not alive.any():
                break
            pn, err = to_node(p, -(j * step))
            alive &= np.isfinite(pn).all(1) & np.isfinite(err)
            conv = alive & (err <= LINE_TOL)
            notconv += int((alive & ~conv).sum())
            p = np.where(alive[:, None], pn, p)
            sel = np.flatnonzero(conv)
            if sel.size:
                c = p[sel].T
                ev = np.stack([ndi.map_coordinates(Ee, c, order=1, mode="constant", cval=np.nan) for Ee in E])
                good = np.isfinite(ev).all(0) & (ev > 0).all(0)
                Eraw[:, sel[good], j[sel[good]]] = ev[:, good]
                M[sel[good], j[sel[good]]] = True
                for q in range(len(ex)):
                    w = ndi.map_coordinates(exm[q], c, order=1, mode="constant", cval=0.0)
                    val = ndi.map_coordinates(ex0[q], c, order=1, mode="constant", cval=0.0)
                    X[q, sel, j[sel]] = np.where(w > 1 - 1e-9, val, np.nan)
    Evox = np.asarray(echoes, np.float64)[(slice(None), *np.nonzero(dom))]
    F = np.zeros((len(which), N, n))
    sds = []
    for i, e in enumerate(which):
        okv = np.isfinite(Evox[e]) & (Evox[e] > 0)
        sd = float(np.std(np.log(Evox[e][okv])))
        F[i] = np.where(M, np.log(np.where(M, Eraw[e], 1.0)) / sd, 0.0)
        sds.append(sd)
    other = [e for e in range(3) if e not in which]
    return Lines(np.arange(n) * step, F, M, np.where(M, Eraw[other[0]], np.nan), X, j0, u0, g0, sds, notconv)


# ------------------------------------------------------------------ the solve (second form)
#
# Unknown: Δ = τ − τ_start at the domain's voxels (the plan's δ, τ = τ_start
# + δ). An iteration's shifts are measured on the current field, whose Δ is
# Δ_prev, so its data rows are on the increment Δ − Δ_prev; the regularity
# rows are on Δ itself, so that the smoothness and the pull of |∇τ| to the
# start field's hold for the field and are not forgotten from one iteration
# to the next. Below δ stands for Δ in the regularity rows and for the
# increment in the data rows. Δ = 0 at the voxels that the
# surface cuts: the domain's voxels with a face neighbour outside the surface
# (φ ≤ 0). At the domain's other borders nothing is fixed: a neighbour that
# is not in the domain is replaced by the voxel itself in a first or second
# difference (zero flux), and a mixed difference with a corner outside the
# domain is left out.
#
# Rows (plain differences per voxel step, not divided by the voxel size):
# - data, per face pair (x, y) with weight w > 0: √w (δ(x) − δ(y) + s_xy),
#   s_xy and w from flattening.pair_shifts at the node nearest x's own u;
# - along the levels, weight μ_t: t1ᵀ H t1 and t2ᵀ H t2, H the matrix of
#   second differences of δ, t1 and t2 two unit vectors perpendicular to
#   n = ∇τ / |∇τ| of the current field at the voxel (t1 = n × the axis on
#   which n is smallest, normalised; t2 = n × t1). No cross row t1ᵀ H t2, so
#   the rows depend on that choice of t1;
# - across the levels, weight μ_n: nᵀ H n;
# - the pull of |∇τ| to the start field's, weight ν: n · (first differences
#   of δ).
# A voxel with no finite gradient has no regularity rows (counted).
# - the gauge (gauge_rows; optional), one row per level of the current field
#   (nodes every GAUGE_BIN in u = −τ, linear weights): W · (the weighted mean
#   of Δ over the node's voxels) = 0. The shifts are in units of τ, so a field
#   that compresses its levels lowers every shift without aligning anything;
#   the rows say that a level keeps its name on average over the domain, as
#   D3's horizons do (the mean of r over the columns is 0 at each level).
# The normal equations are solved by CG (scipy.sparse.linalg.cg) with the
# diagonal as preconditioner, to CG_RTOL or CG_MAXITER.

CG_RTOL = 1e-6
CG_MAXITER = 3000
GAUGE_BIN = 0.08
#: W: against a level's pair weights (about 4,000 per level) W² = 4e6
GAUGE_W = 2000.0


def gauge_rows(u: np.ndarray, bin_: float = GAUGE_BIN) -> tuple[Any, np.ndarray, np.ndarray]:
    """(G, nodes, support): G (K, N) with rows summing to 1, G @ Δ the weighted
    mean of Δ at each node; nodes the u of the rows; support their summed
    weights. u (N,) the current field's u at the domain's voxels, clipped at
    0; nodes with no voxel have no row."""
    import scipy.sparse as sp

    q = np.maximum(np.asarray(u, np.float64), 0.0) / bin_
    k0 = np.floor(q).astype(np.int64)
    f = q - k0
    n, K = len(q), int(k0.max()) + 2
    me = np.arange(n)
    H = sp.csr_matrix((np.concatenate([1.0 - f, f]), (np.concatenate([k0, k0 + 1]), np.concatenate([me, me]))),
                      shape=(K, n))
    sup = np.asarray(H.sum(1)).ravel()
    has = sup > 1e-9
    return (sp.diags(1.0 / sup[has]) @ H[has]).tocsr(), np.flatnonzero(has) * bin_, sup[has]


def surface_cut(dom: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """(N,) the domain's voxels with a face neighbour where φ ≤ 0."""
    out = np.asarray(phi) <= 0
    near = np.zeros(dom.shape, bool)
    for a in range(3):
        for d in (-1, 1):
            sh = np.roll(out, d, axis=a)
            edge = [slice(None)] * 3
            edge[a] = 0 if d == 1 else -1
            sh[tuple(edge)] = False
            near |= sh
    cut: np.ndarray = near[dom]
    return cut


@dataclass
class Stencils:
    """Difference matrices over the domain's voxels (N × N, plain differences)."""

    d1: list[Any]              # per axis: (δ(+) − δ(−)) / 2, zero flux
    d2: list[Any]              # per axis: δ(+) − 2 δ + δ(−), zero flux
    dm: dict[tuple[int, int], Any]  # (a, b), a < b: mixed, 0 where a corner is missing


def stencils(dom: np.ndarray) -> Stencils:
    import scipy.sparse as sp

    N = int(dom.sum())
    idx = -np.ones(dom.shape, np.int64)
    idx[dom] = np.arange(N)
    ijk = np.argwhere(dom)
    shape = np.asarray(dom.shape)
    me = np.arange(N)

    def nb(off: tuple[int, int, int]) -> np.ndarray:
        q = ijk + np.asarray(off)
        ok = (q >= 0).all(1) & (q < shape).all(1)
        j = -np.ones(N, np.int64)
        j[ok] = idx[tuple(q[ok].T)]
        return j

    def mat(cols: list[np.ndarray], vals: list[np.ndarray], keep: np.ndarray | None = None) -> Any:
        r = np.concatenate([me if keep is None else me[keep]] * len(cols))
        return sp.csr_matrix((np.concatenate(vals), (r, np.concatenate(cols))), shape=(N, N))

    d1, d2 = [], []
    for a in range(3):
        e = [0, 0, 0]
        e[a] = 1
        p, m = nb((e[0], e[1], e[2])), nb((-e[0], -e[1], -e[2]))
        pp, mm = np.where(p >= 0, p, me), np.where(m >= 0, m, me)
        one = np.ones(N)
        d1.append(mat([pp, mm], [0.5 * one, -0.5 * one]))
        d2.append(mat([pp, me, mm], [one, -2.0 * one, one]))
    dm: dict[tuple[int, int], Any] = {}
    for a in range(3):
        for b in range(a + 1, 3):
            cs = []
            for sa, sb in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                e = [0, 0, 0]
                e[a], e[b] = sa, sb
                cs.append(nb((e[0], e[1], e[2])))
            keep = np.all([c >= 0 for c in cs], axis=0)
            q = 0.25 * np.ones(int(keep.sum()))
            dm[(a, b)] = mat([cs[0][keep], cs[1][keep], cs[2][keep], cs[3][keep]], [q, -q, -q, q], keep)
    return Stencils(d1, d2, dm)


def regularity(st: Stencils, g: np.ndarray) -> tuple[Any, Any, Any, Any, int]:
    """(T1, T2, Nn, G1, voxels without a direction): the rows' matrices."""
    import scipy.sparse as sp

    gn = np.linalg.norm(g, axis=1)
    ok = np.isfinite(g).all(1) & (gn > 0)
    n = np.where(ok[:, None], g / np.where(ok, gn, 1.0)[:, None], 0.0)
    k = np.argmin(np.abs(n), axis=1)
    ax = np.zeros_like(n)
    ax[np.arange(len(n)), k] = 1.0
    t1 = np.cross(n, ax)
    l1 = np.linalg.norm(t1, axis=1)
    t1 = np.where(ok[:, None], t1 / np.where(l1 > 0, l1, 1.0)[:, None], 0.0)
    t2 = np.cross(n, t1)

    def quad(d: np.ndarray) -> Any:
        M = sum(sp.diags(d[:, a] ** 2) @ st.d2[a] for a in range(3))
        for (a, b), Dm in st.dm.items():
            M = M + sp.diags(2.0 * d[:, a] * d[:, b]) @ Dm
        return M.tocsr()

    G1 = sum(sp.diags(n[:, a]) @ st.d1[a] for a in range(3)).tocsr()
    return quad(t1), quad(t2), quad(n), G1, int((~ok).sum())


def pair_numbers(shift: np.ndarray, weight: np.ndarray, pairs: np.ndarray, j0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(s, w) per pair: the estimator's shift and weight at the node nearest
    the first voxel's own u."""
    n = shift.shape[1]
    rows = np.arange(len(pairs))
    jx = np.clip(j0[pairs[:, 0]], 0, n - 1)
    return shift[rows, jx].astype(np.float64), weight[rows, jx].astype(np.float64)


def solve_delta(pairs: np.ndarray, s: np.ndarray, w: np.ndarray, st: Stencils, g: np.ndarray, fixed: np.ndarray,
                mu_t: float, mu_n: float, nu: float, prev: np.ndarray | None = None,
                data: np.ndarray | None = None, gauge: Any = None, gauge_w: float = GAUGE_W,
                scale: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """One least-squares solve. prev (N,): Δ_prev = the current field − the
    start field (default 0). Returns the increment Δ − Δ_prev (N,). data (P,):
    the pairs that give a data row (default all with w > 0). gauge: G of
    gauge_rows (default no gauge); GᵀG is dense, so it is applied as an
    operator, and the preconditioner is the exact inverse of D + W² GᵀG, D the
    diagonal of the other rows' normal matrix (Woodbury, one small dense
    system of the number of levels). scale (P,): g_xy, each data row divided
    by it, (δ(x) − δ(y) + s) / g_xy with the same weight w (default 1); a pair
    whose g_xy is not finite and > 0 has no data row. No floor on g_xy."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import LinearOperator, cg

    N = len(fixed)
    use = (w > 0) if data is None else (data & (w > 0))
    noscale = 0
    if scale is not None:
        good = np.isfinite(scale) & (scale > 0)
        noscale = int((use & ~good).sum())
        use = use & good
        w = np.where(good, w / np.where(good, scale, 1.0) ** 2, 0.0)
    P = int(use.sum())
    x, y = pairs[use, 0], pairs[use, 1]
    A = sp.csr_matrix((np.concatenate([np.ones(P), -np.ones(P)]), (np.tile(np.arange(P), 2), np.concatenate([x, y]))),
                      shape=(P, N))
    T1, T2, Nn, G1, nodir = regularity(st, g)
    Wd = sp.diags(w[use])
    M = (A.T @ Wd @ A + mu_t * (T1.T @ T1 + T2.T @ T2) + mu_n * (Nn.T @ Nn) + nu * (G1.T @ G1)).tocsr()
    pv = np.zeros(N) if prev is None else np.asarray(prev, np.float64)
    rhs = A.T @ (w[use] * (A @ pv - s[use]))
    free = ~fixed
    Mf = M[free][:, free]
    bf = rhs[free]
    dg = Mf.diagonal()
    Gf = None if gauge is None else gauge[:, np.flatnonzero(free)].tocsr()
    lone = dg <= 0
    dinv = np.where(lone, 1.0, 1.0 / np.where(lone, 1.0, dg))
    if lone.any():
        Mf = (Mf + sp.diags(lone.astype(np.float64))).tocsr()
    its = [0]

    def cb(_: Any) -> None:
        its[0] += 1

    GfT = None if Gf is None else Gf.T.tocsr()
    small = None
    if Gf is not None:
        small = np.linalg.inv(np.eye(Gf.shape[0]) / gauge_w**2 + (Gf @ sp.diags(dinv) @ GfT).toarray())

    def precondition(v: np.ndarray) -> np.ndarray:
        y = dinv * v
        return y if small is None else y - dinv * (GfT @ (small @ (Gf @ y)))

    def apply(v: np.ndarray) -> np.ndarray:
        r_ = Mf @ v
        return r_ if Gf is None else r_ + gauge_w**2 * (GfT @ (Gf @ v))

    sol, flag = cg(LinearOperator(Mf.shape, matvec=apply, dtype=np.float64), bf, rtol=CG_RTOL, maxiter=CG_MAXITER,
                   x0=pv[free], M=LinearOperator(Mf.shape, matvec=precondition, dtype=np.float64), callback=cb)
    rel = float(np.linalg.norm(apply(sol) - bf) / max(np.linalg.norm(bf), 1e-300))
    tot = np.zeros(N)
    tot[free] = sol
    delta = tot - np.where(fixed, 0.0, pv)
    res = A @ delta + s[use]
    info = dict(DataRows=P, Unknowns=int(free.sum()), Fixed=int(fixed.sum()), UnknownsWithNoRow=int(lone.sum()),
                VoxelsWithoutDirection=nodir, CGIterations=its[0], CGFlag=int(flag), CGRelResidual=rel,
                Converged=bool(flag == 0), CGRtol=CG_RTOL, CGMaxIter=CG_MAXITER,
                DataRmsBefore=float(np.sqrt((w[use] * s[use] ** 2).sum() / w[use].sum())),
                DataRmsAfterLinear=float(np.sqrt((w[use] * res**2).sum() / w[use].sum())),
                RegularityRms=dict(T=float(np.sqrt(((T1 @ tot) ** 2 + (T2 @ tot) ** 2).mean())),
                                   N=float(np.sqrt(((Nn @ tot) ** 2).mean())),
                                   G=float(np.sqrt(((G1 @ tot) ** 2).mean()))))
    if scale is not None:
        info["RowScale"] = dict(p0_p5_p50_p95=[round(float(v), 4) for v in np.percentile(scale[use], (0, 5, 50, 95))],
                                PairsWithoutScale=noscale)
    if gauge is not None:
        info["GaugeMeanAfter"] = [round(float(v), 7) for v in gauge @ tot]
        info["GaugeMeanAbsMax"] = float(np.abs(gauge @ tot).max())
        info["GaugeW"] = gauge_w
    return delta, info
