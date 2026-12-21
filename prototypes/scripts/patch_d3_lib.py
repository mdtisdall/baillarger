"""Work item 4 of docs/plans/patch-outside-in.md (D3: alignment of the
profiles in the unfolded volume): the columns' samples as the arrays of
baillarger.flatten / baillarger.flattening, the pairs, the features, the
level of a sample and the field in the volume.

- Columns: patch_columns.py with --end-depth (the label-free end) on the
  start field, CAND_DIR/columns-end<D>/columns.npz. A column's coordinate is
  u = −τ_start; its samples are the unfolded volume's steps of u (0.04 from
  0) up to D, the raw echoes and the path position there (unfold_xyz).
- Valid: the column reaches the sample and the three echoes are finite there
  (a moved start, or a start coordinate above 0, has no sample at u = 0).
- Features (FEATURE_ECHOES, 0-based echoes 1 and 2): log echo at the valid
  samples, divided by its SD over all valid samples; 0 where not valid (the
  estimators read only valid samples). No trend, nothing set by a label.
- Pairs: the surface mesh's edges whose two vertices are both columns, each
  edge once, the column of the smaller mesh-vertex index first.
- The level of a sample: flatten.tau_of (the horizons made monotone first).
- The field in the volume: δ = τ_D3 − τ_start at each sample, spread to the
  8 voxels round it with trilinear weights; the voxel's value is the
  weighted mean; τ_D3 = τ_start + δ where a voxel has weight.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

from baillarger import flatten as FL

#: the features: 0-based echo indices (echoes 1 and 2); echo 3 is never one
FEATURE_ECHOES = (0, 1)
#: the label-free end of the columns (coordinate, mm for D0)
END_DEPTH = 4.4
#: the samples' step of u (the unfolded volume's DEPTH_STEP)
STEP = 0.04
#: the levels' spacing (flattening.DTAU)
DTAU = 0.08


@dataclass
class Columns:
    """The start field's columns, cut to u ≤ END_DEPTH."""

    u: np.ndarray        # (n,) the sample coordinates
    echoes: np.ndarray   # (N, n, 3) raw echoes, NaN where not reached
    xyz: np.ndarray      # (N, n, 3) box voxel coordinates of the samples
    valid: np.ndarray    # (N, n)
    vertex: np.ndarray   # (N,) mesh vertex of each column
    uv: np.ndarray       # (N, 2) flat-map position (mm)
    start_moved: np.ndarray
    raw: dict[str, Any]  # the whole columns.npz


def load_columns(start_dir: Path, end_depth: float = END_DEPTH, suffix: str = "") -> Columns:
    p = Path(start_dir) / f"columns-end{end_depth:g}{suffix}" / "columns.npz"
    z = dict(np.load(p))
    u_all = np.asarray(z["u_coord"], np.float64)
    keep = u_all <= end_depth + 1e-9
    u = u_all[keep]
    E = np.asarray(z["unfold"], np.float64)[:, keep]
    X = np.asarray(z["unfold_xyz"], np.float64)[:, keep]
    valid = np.isfinite(E).all(-1) & np.isfinite(X).all(-1) & (E > 0).all(-1)
    return Columns(u, E, X, valid, np.asarray(z["vertex"], np.int64), np.asarray(z["uv"], np.float64),
                   np.asarray(z["start_moved"], bool), z)


def features(E: np.ndarray, valid: np.ndarray, echoes: tuple[int, ...] = FEATURE_ECHOES
             ) -> tuple[np.ndarray, list[float]]:
    """(nf, N, n): log echo / its SD over the valid samples; 0 where not valid."""
    F = np.zeros((len(echoes), *valid.shape))
    sds = []
    for i, e in enumerate(echoes):
        le = np.log(np.where(valid, E[..., e], 1.0))
        sd = float(np.std(le[valid]))
        F[i] = np.where(valid, le / sd, 0.0)
        sds.append(sd)
    return F, sds


def pairs_from_mesh(F_mesh: np.ndarray, vertex: np.ndarray) -> np.ndarray:
    """(P, 2) column indices: mesh edges with both ends columns, each once,
    the smaller mesh-vertex index first."""
    col = -np.ones(int(max(F_mesh.max(), vertex.max())) + 1, np.int64)
    col[vertex] = np.arange(len(vertex))
    e = np.concatenate([F_mesh[:, [0, 1]], F_mesh[:, [1, 2]], F_mesh[:, [2, 0]]])
    e = np.sort(e, axis=1)
    e = np.unique(e, axis=0)
    c = col[e]
    ok = (c >= 0).all(1)
    return c[ok]


def levels_of(z: np.ndarray, tau: np.ndarray, u: np.ndarray) -> np.ndarray:
    """(N, n) the level of each sample u on each column (flatten.tau_of), NaN
    past the column's last level."""
    out = np.full((z.shape[0], len(u)), np.nan)
    for k, uk in enumerate(u):
        out[:, k] = FL.tau_of(np.full(z.shape[0], uk), z, tau)
    return out


def reversals(z: np.ndarray, dtau: float = DTAU) -> dict[str, Any]:
    """Depth order before anything is made monotone: 1 + dr/dλ = Δz / Δλ."""
    g = np.diff(z, axis=1) / dtau
    bad = g <= 0
    lv = np.flatnonzero(bad.any(0))
    return dict(
        ColumnsWithReversal=int(bad.any(1).sum()),
        Columns=int(z.shape[0]),
        IntervalsWithReversal=int(bad.sum()),
        LevelIntervalsWhereReversed={f"{j * dtau:.2f}-{(j + 1) * dtau:.2f}": int(bad[:, j].sum()) for j in lv},
        Stretch_p1_p5_p50_p95_p99=[round(float(x), 4) for x in np.percentile(g, [1, 5, 50, 95, 99])],
        StretchMin=round(float(g.min()), 4),
    )


def splat(xyz: np.ndarray, delta: np.ndarray, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean of delta at the 8 voxels round each sample (trilinear
    weights): (mean, weight sum) on the box grid."""
    ok = np.isfinite(delta) & np.isfinite(xyz).all(-1)
    p = xyz[ok]
    d = delta[ok]
    i0 = np.floor(p).astype(np.int64)
    fr = p - i0
    num = np.zeros(int(np.prod(shape)))
    den = np.zeros(int(np.prod(shape)))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                idx = i0 + np.array([dx, dy, dz])
                w = (np.where(dx, fr[:, 0], 1 - fr[:, 0]) * np.where(dy, fr[:, 1], 1 - fr[:, 1])
                     * np.where(dz, fr[:, 2], 1 - fr[:, 2]))
                inb = (idx >= 0).all(1) & (idx < np.array(shape)).all(1) & (w > 0)
                flat = np.ravel_multi_index(tuple(idx[inb].T), shape)
                np.add.at(num, flat, w[inb] * d[inb])
                np.add.at(den, flat, w[inb])
    mean = np.full(int(np.prod(shape)), np.nan)
    has = den > 0
    mean[has] = num[has] / den[has]
    return mean.reshape(shape), den.reshape(shape)


def resample_features(F: np.ndarray, valid: np.ndarray, q: np.ndarray, step: float = STEP
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Features (nf, N, n) and valid (N, n) at the coordinates q (N, m), linear;
    valid where both bracketing samples are valid (where q falls on a sample,
    that sample alone)."""
    n = valid.shape[1]
    x = q / step
    i0 = np.floor(x).astype(np.int64)
    w = x - i0
    inb = (i0 >= 0) & (i0 + 1 <= n - 1) | ((i0 == n - 1) & (w < 1e-9))
    a = np.clip(i0, 0, n - 1)
    b = np.clip(i0 + 1, 0, n - 1)
    rows = np.arange(valid.shape[0])[:, None]
    exact = w < 1e-9
    ok = inb & valid[rows, a] & (valid[rows, b] | exact)
    Fo = (1 - w)[None] * F[:, rows, a] + w[None] * F[:, rows, b]
    Fo = np.where(ok[None], Fo, 0.0)
    return Fo, ok


def spread(x: np.ndarray) -> dict[str, Any]:
    x = x[np.isfinite(x)]
    if not x.size:
        return dict(n=0)
    p = np.percentile(x, [5, 25, 50, 75, 95])
    return dict(n=int(x.size), p5=round(float(p[0]), 4), p25=round(float(p[1]), 4),
                p50=round(float(p[2]), 4), p75=round(float(p[3]), 4), p95=round(float(p[4]), 4),
                IQR=round(float(p[3] - p[1]), 4), SD=round(float(np.std(x)), 4))


def first_samples(cols: Columns, out: np.ndarray | None = None) -> dict[str, Any]:
    """Why a column has no valid sample at u = 0, and where its first valid
    sample is. The start depth is −τ_start at the column's start (u below it
    has no sample: the unfolded volume is NaN below the start's coordinate)."""
    coord0 = np.asarray(cols.raw["coord"], np.float64)[:, 0]
    start_depth = -coord0
    v0 = cols.valid[:, 0]
    E0 = cols.echoes[:, 0]
    reached0 = np.isfinite(cols.xyz[:, 0]).all(-1)
    fin = np.isfinite(E0)
    has = cols.valid.any(1)
    first = np.where(has, np.argmax(cols.valid, 1), -1)
    first_u = np.where(has, cols.u[np.maximum(first, 0)], np.nan)
    bad = ~v0
    rep: dict[str, Any] = dict(
        ColumnsValidAtU0=int(v0.sum()), ColumnsNotValidAtU0=int(bad.sum()),
        NotValid_StartDepthAbove0=int((bad & (start_depth > 0)).sum()),
        NotValid_StartDepthAtOrBelow0=int((bad & (start_depth <= 0)).sum()),
        NotValid_NotReached=int((bad & ~reached0).sum()),
        NotValid_EchoNotFinite={f"echo{e + 1}": int((bad & reached0 & ~fin[:, e]).sum()) for e in range(3)},
        NotValid_StartMoved=int((bad & cols.start_moved).sum()),
        StartDepth_valid=spread(start_depth[v0]), StartDepth_notvalid=spread(start_depth[bad]),
        FirstValidU_notvalid_at0=spread(first_u[bad]),
        FirstValidU_counts={f"{u:.2f}": int((np.isclose(first_u[bad], u)).sum()) for u in cols.u[:6]},
        ColumnsWithNoValidSample=int((~has).sum()),
    )
    if out is not None:
        rep["NotValid_LeftOut"] = int((bad & out).sum())
    return rep


def roughness(pairs: np.ndarray, r: np.ndarray, tau: np.ndarray, S: np.ndarray, W: np.ndarray,
              step: float = STEP) -> dict[str, Any]:
    """By level: |r_w − r_v| over the pairs, |s_vw| at the level (read where v's
    horizon is, as the fit reads it), and the share of pair samples with
    weight 0 (no sample there counts as weight 0)."""
    v, w = pairs[:, 0], pairs[:, 1]
    q = (tau[None] + r[v]) / step
    s, ins = FL.interp_last(S.astype(np.float64), q)
    wt, _ = FL.interp_last(W.astype(np.float64), q)
    wt = np.where(ins, wt, 0.0)
    dr = np.abs(r[w] - r[v])
    out = {}
    for j, t in enumerate(tau):
        sj = np.abs(s[:, j][ins[:, j]])
        out[f"{t:.2f}"] = dict(
            dR_p50_p90_p99=[round(float(x), 4) for x in np.percentile(dr[:, j], [50, 90, 99])],
            AbsS_p50_p90_p99=([round(float(x), 4) for x in np.percentile(sj, [50, 90, 99])] if sj.size else None),
            WeightZeroShare=round(float((wt[:, j] <= 0).mean()), 4))
    return out


def disc_mean(F: np.ndarray, valid: np.ndarray, uv: np.ndarray, rho: float) -> tuple[np.ndarray, list[float]]:
    """Each column's features at each sample index replaced by the mean over
    the columns within rho (mm) on the flat map (a plain disc mean of their
    valid samples, the centre column included); valid where the centre
    column's sample is (it always has itself). rho = 0: F unchanged. Returns
    (F', per feature SD(F' over valid) / SD(F over valid))."""
    if rho <= 0:
        return F, [1.0] * F.shape[0]
    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree

    pairs = cKDTree(uv).query_pairs(rho, output_type="ndarray")
    N = len(uv)
    i = np.concatenate([pairs[:, 0], pairs[:, 1], np.arange(N)])
    j = np.concatenate([pairs[:, 1], pairs[:, 0], np.arange(N)])
    A = csr_matrix((np.ones(len(i)), (i, j)), shape=(N, N))
    V = valid.astype(np.float64)
    cnt = A @ V
    out = np.zeros_like(F)
    ratio = []
    for f in range(F.shape[0]):
        m = (A @ (F[f] * V)) / np.maximum(cnt, 1.0)
        out[f] = np.where(valid, m, 0.0)
        ratio.append(round(float(np.std(out[f][valid]) / np.std(F[f][valid])), 4))
    return out, ratio


# ------------------------------------------------- F: smoothness, noise reference

#: the smoothness rows' minimum number of mesh neighbours
MIN_NEIGHBOURS = 3
#: the seed of the noise volumes of the noise-only energy reference
NOISE_SEED = 20261221


def laplacian_rows(pairs: np.ndarray, N: int) -> tuple[Any, int]:
    """(rows, N): for every column v with at least MIN_NEIGHBOURS mesh
    neighbours among the columns (the pairs), the row e_v − (1/deg) Σ_w e_w.
    Returns (L, number of rows)."""
    from scipy.sparse import coo_matrix

    v = np.concatenate([pairs[:, 0], pairs[:, 1]])
    w = np.concatenate([pairs[:, 1], pairs[:, 0]])
    deg = np.bincount(v, minlength=N)
    keep = deg >= MIN_NEIGHBOURS
    rows_of = -np.ones(N, np.int64)
    rows_of[keep] = np.arange(int(keep.sum()))
    m = keep[v]
    rr = np.concatenate([rows_of[keep], rows_of[v[m]]])
    cc = np.concatenate([np.flatnonzero(keep), w[m]])
    vv = np.concatenate([np.ones(int(keep.sum())), -1.0 / deg[v[m]]])
    L = coo_matrix((vv, (rr, cc)), shape=(int(keep.sum()), N)).tocsr()
    return L, int(keep.sum())


def fit_smooth(pairs: np.ndarray, S: np.ndarray, W: np.ndarray, N: int, mu: float, L: Any,
               n_outer: int = 4, r0: np.ndarray | None = None, eps: float = 0.2, anchor: float = 10.0,
               maxiter: int = 3000, rtol: float = 1e-7, log: Any = None, precond: str = "line",
               data_diag: bool = True) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """A copy of flatten.fit_warp's loop (flattening.fit's call: s_lo = 0, the
    anchor at level 0, the line preconditioner; the same data rows by
    flatten.data_rows and the same prior by flatten.prior_matrix) with one
    more prior block: √μ (r_v − mean of r_w over v's mesh neighbours) = 0 at
    every level, for the rows of L (laplacian_rows). μ = 0 adds nothing.
    precond: "line" (fit_warp's) or "prior" (PriorPreconditioner, built
    once per fit at the first outer iteration; data_diag: with the data rows'
    mean diagonal per level)."""
    import time as _time
    from scipy.sparse import identity, kron
    from scipy.sparse.linalg import cg

    n = S.shape[1]
    tau_max = DTAU * np.floor((n - 1) * STEP / DTAU + 1e-9)
    K = int(round(tau_max / DTAU)) + 1
    tau = np.arange(K, dtype=float) * DTAU
    r = np.zeros((N, K)) if r0 is None else r0.copy()
    R = FL.prior_matrix(N, K, eps, anchor, 0)
    if mu > 0:
        R = (R + mu * kron((L.T @ L).tocsr(), identity(K, format="csr"), format="csr")).tocsr()
    info: list[dict[str, Any]] = []
    pp = None
    for it in range(n_outer):
        Ad, bd, sw = FL.data_rows(pairs, S, W, r, tau, STEP)
        AtA = (Ad.T @ Ad).tocsr()
        M = (AtA + R).tocsr()
        rhs = Ad.T @ bd
        dg = M.diagonal()
        extra: dict[str, Any] = {}
        if precond == "line":
            pre = FL.line_preconditioner(dg.reshape(-1, K), -(eps**2))
        else:
            if pp is None:
                dd = AtA.diagonal().reshape(N, K).mean(0) if data_diag else np.zeros(K)
                pp = PriorPreconditioner(N, K, eps, anchor, mu, L, dd)
                extra = dict(factor_seconds=pp.factor_seconds, factor_nnz=pp.factor_nnz)
            pre = pp.operator()
        n_it = [0]

        def cb(_: Any, n_it: list[int] = n_it) -> None:
            n_it[0] += 1

        t0 = _time.time()
        x, flag = cg(M, rhs, x0=r.ravel(), rtol=rtol, maxiter=maxiter, M=pre, callback=cb)
        extra["solve_seconds"] = round(_time.time() - t0, 3)
        r = x.reshape(N, K)
        res = Ad @ x - bd
        den = float(np.sum(sw**2))
        rms = float(np.sqrt(np.sum(res**2) / den)) if den > 0 else 0.0
        sm = float(np.sqrt(np.mean((L @ r) ** 2))) if L.shape[0] else 0.0
        rel = float(np.linalg.norm(M @ x - rhs) / max(np.linalg.norm(rhs), 1e-300))
        info.append(dict(outer=it, cg_iters=n_it[0], cg_flag=int(flag), cg_rel_residual=rel,
                         data_rows=int(sw.size), weighted_rms_mm=rms, smooth_rms=sm, **extra))
        if log:
            log(f"outer {it}: {sw.size:,} data rows, cg {n_it[0]} (flag {flag}), weighted rms {rms:.4f}, "
                f"rms of the smoothness residual {sm:.4f}")
    return tau, r, info


def noise_features(cols: Columns, sigma: np.ndarray, sds: list[float], shape: tuple[int, ...],
                   echoes: tuple[int, ...] = FEATURE_ECHOES, seed: int = NOISE_SEED) -> np.ndarray:
    """(nf, N, n) noise-only features: three white-noise volumes on the box
    grid (SD 1, one per echo, seed NOISE_SEED), each sampled at the columns'
    sample positions (unfold_xyz) by the columns' sampler (trilinear,
    map_coordinates order 1, no prefilter), scaled as the features are:
    × the echo's thermal σ / the echo's own value at the sample (the noise of
    log echo), / the feature's SD. 0 where not valid."""
    from scipy import ndimage as ndi

    rng = np.random.default_rng(seed)
    vols = [rng.standard_normal(shape) for _ in range(3)]
    N, n = cols.valid.shape
    p = np.nan_to_num(cols.xyz.reshape(-1, 3)).T
    out = np.zeros((len(echoes), N, n))
    for i, e in enumerate(echoes):
        nz = ndi.map_coordinates(vols[e], p, order=1, mode="constant", cval=0.0, prefilter=False).reshape(N, n)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[i] = np.where(cols.valid, nz * sigma[e] / cols.echoes[..., e] / sds[i], 0.0)
    return out


def noise_energy_ref(Fn: np.ndarray, M: np.ndarray, pairs: np.ndarray, S: np.ndarray, chunk: int = 20000
                     ) -> tuple[float, np.ndarray, np.ndarray]:
    """The noise-only energy: flatten.shifts on the noise features with n_iter
    = 0 and s0 = the real shifts S, so the energy is flatten.shifts' own
    formula read at the real shifts' positions (the same valid samples).
    Returns (median over the valid samples, energy, valid)."""
    P, n = S.shape
    EN = np.zeros((P, n), np.float32)
    VA = np.zeros((P, n), bool)
    for a in range(0, P, chunk):
        p = pairs[a:a + chunk]
        _, _, en, va = FL.shifts(Fn[:, p[:, 0]], Fn[:, p[:, 1]], M[p[:, 0]], M[p[:, 1]], STEP,
                                 n_iter=0, s0=np.asarray(S[a:a + chunk], np.float64))
        EN[a:a + chunk], VA[a:a + chunk] = en, va
    return float(np.median(EN[VA])), EN, VA


class PriorPreconditioner:
    """The inverse of P = I_N ⊗ (T + D) + μ (LᵀL) ⊗ I_K, as a
    LinearOperator on fit_smooth's unknowns (index v K + j).

    T (K × K): flatten.prior_matrix's block for one column (ε rows along λ
    and the anchor at level 0); in prior_matrix it is the same for every
    column (no level is masked). D = diag(d): the data normal matrix's
    diagonal averaged over the columns, one number per level. T + D is
    diagonalised once, T + D = Q Σ Qᵀ (dense, K × K); a solve is X ↦ X Q
    (along λ), then for each mode k the sparse system (σ_k I + μ LᵀL) y =
    (X Q)[:, k] on the column graph (scipy.sparse.linalg.splu, factored once
    here), then back by Qᵀ. The data rows' coupling between columns is not
    in P."""

    def __init__(self, N: int, K: int, eps: float, anchor: float, mu: float, L: Any, d: np.ndarray) -> None:
        import time as _time

        from scipy.sparse import identity
        from scipy.sparse.linalg import splu

        T = FL.prior_matrix(1, K, eps, anchor, 0).toarray() + np.diag(d)
        sig, Q = np.linalg.eigh(T)
        self.N, self.K, self.Q, self.sig = N, K, Q, sig
        t0 = _time.time()
        self.lu: list[Any] = []
        nnz = 0
        if mu > 0:
            G = (L.T @ L).tocsc()
            I = identity(N, format="csc")
            for k in range(K):
                f = splu((sig[k] * I + mu * G).tocsc(), permc_spec="COLAMD")
                nnz += f.L.nnz + f.U.nnz
                self.lu.append(f)
        self.factor_seconds = round(_time.time() - t0, 3)
        self.factor_nnz = int(nnz)
        self.sigma_min_max = (float(sig.min()), float(sig.max()))

    def solve(self, b: Any) -> np.ndarray:
        X = np.asarray(b, np.float64).reshape(self.N, self.K) @ self.Q
        if self.lu:
            Y = np.empty_like(X)
            for k, f in enumerate(self.lu):
                Y[:, k] = f.solve(X[:, k])
        else:
            Y = X / self.sig[None]
        out: np.ndarray = (Y @ self.Q.T).ravel()
        return out

    def operator(self) -> Any:
        from scipy.sparse.linalg import LinearOperator

        n = self.N * self.K
        return LinearOperator((n, n), matvec=self.solve, dtype=float)


def edge_depth_of(cols: Columns, d0_columns: Path, edges: Path) -> np.ndarray:
    """Item 3's contrast-edge coordinate (edges npz's edge_depth, on the
    columns of d0_columns) for each of cols' columns, mapped by vertex; NaN
    where there is none."""
    v3 = np.asarray(np.load(d0_columns)["vertex"], np.int64)
    with np.load(edges) as ze:
        e3 = np.asarray(ze["edge_depth"], np.float64)
    idx = {int(v): i for i, v in enumerate(v3)}
    m = np.array([idx.get(int(v), -1) for v in cols.vertex])
    return np.where(m >= 0, e3[np.maximum(m, 0)], np.nan)


def splat_sums(xyz: np.ndarray, delta: np.ndarray, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """The trilinear splat's numerator Σ w δ and denominator Σ w on the box
    grid (splat's mean is their ratio)."""
    mean, den = splat(xyz, delta, shape)
    num = np.where(den > 0, mean * den, 0.0)
    return num, den


#: the second write-back's floor on the smoothed weight
W2_MIN_WEIGHT = 1e-3


def harmonic_fill(values: np.ndarray, known: np.ndarray, domain: np.ndarray, rtol: float = 1e-8,
                  maxiter: int = 50000) -> tuple[np.ndarray, dict[str, Any]]:
    """values on domain: the known voxels as given; the others the solution
    of the 6-neighbour graph Laplace equation on the domain's unknown voxels
    with the known ones as Dirichlet values and zero flux across the domain's
    border (a neighbour outside the domain is left out of the stencil).
    Unknown connected parts with no known neighbour stay NaN (counted). CG
    (scipy.sparse.linalg.cg) with the diagonal as preconditioner."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import LinearOperator, cg

    shape = values.shape
    unk = domain & ~known
    idx = -np.ones(shape, np.int64)
    ui = np.argwhere(unk)
    n = len(ui)
    idx[tuple(ui.T)] = np.arange(n)
    rows, cols, diag, rhs = [], [], np.zeros(n), np.zeros(n)
    kv = np.where(known, values, 0.0)
    for ax in range(3):
        for s in (-1, 1):
            nb = ui.copy()
            nb[:, ax] += s
            inb = (nb[:, ax] >= 0) & (nb[:, ax] < shape[ax])
            src = np.flatnonzero(inb)
            q = tuple(nb[inb].T)
            ind = domain[q]
            src, q = src[ind], tuple(np.asarray(c)[ind] for c in q)
            diag[src] += 1.0
            isk = known[q]
            np.add.at(rhs, src[isk], kv[q][isk])
            uu = ~isk
            rows.append(src[uu])
            cols.append(idx[q][uu])
    r_, c_ = np.concatenate(rows), np.concatenate(cols)
    adj = sp.csr_matrix((np.ones(len(r_)), (r_, c_)), shape=(n, n))
    ncomp, comp = connected_components(adj, directed=False)
    anchored = np.zeros(ncomp, bool)
    anchored[np.unique(comp[rhs != 0])] = True
    # a component touching a known voxel whose value is 0 is anchored too: count Dirichlet neighbours
    nk = diag - np.asarray(adj.sum(1)).ravel()
    anchored[np.unique(comp[nk > 0])] = True
    keep = anchored[comp]
    A = (sp.diags(diag) - adj).tocsr()[keep][:, keep]
    b = rhs[keep]
    dinv = 1.0 / diag[keep]
    M = LinearOperator(A.shape, matvec=lambda x: dinv * x)
    it = [0]

    def cb(_: Any) -> None:
        it[0] += 1

    x, flag = cg(A, b, rtol=rtol, maxiter=maxiter, M=M, callback=cb)
    rel = float(np.linalg.norm(A @ x - b) / max(np.linalg.norm(b), 1e-300))
    out = np.where(known & domain, values, np.nan)
    sol = np.full(n, np.nan)
    sol[keep] = x
    out[tuple(ui.T)] = sol
    info = dict(Unknowns=int(n), UnknownsFilled=int(keep.sum()), UnknownsNotAnchored=int((~keep).sum()),
                Components=int(ncomp), CGIterations=it[0], CGFlag=int(flag), CGRelResidual=rel, CGRtol=rtol)
    return out, info


def writeback2(xyz: np.ndarray, delta: np.ndarray, domain: np.ndarray, sigma_vox: float
               ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """The second write-back of δ: the trilinear splat's numerator and
    denominator, each smoothed by a Gaussian of sigma_vox voxels
    (scipy.ndimage.gaussian_filter, its default truncation), their ratio where
    the smoothed denominator is ≥ W2_MIN_WEIGHT (measured), then
    harmonic_fill on the rest of the domain (filled). Returns δ on the grid
    (NaN outside the domain), the source (1 measured, 2 filled, 0 none) and
    the fill's info."""
    from scipy.ndimage import gaussian_filter

    num, den = splat_sums(xyz, delta, domain.shape)
    ns, ds = gaussian_filter(num, sigma_vox), gaussian_filter(den, sigma_vox)
    meas = domain & (ds >= W2_MIN_WEIGHT)
    d0 = np.where(meas, ns / np.maximum(ds, 1e-300), np.nan)
    d, info = harmonic_fill(d0, meas, domain)
    src = np.zeros(domain.shape, np.int8)
    src[meas] = 1
    src[domain & ~meas & np.isfinite(d)] = 2
    return d, src, info


def trilinear(grid: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """grid read at box voxel coordinates xyz (..., 3), trilinear; NaN if any
    of the 8 voxels is NaN or outside."""
    from scipy.ndimage import map_coordinates

    p = xyz.reshape(-1, 3)
    ok = np.isfinite(p).all(1)
    out = np.full(len(p), np.nan)
    g = np.nan_to_num(grid, nan=0.0)
    m = np.isfinite(grid).astype(np.float64)
    v = map_coordinates(g, p[ok].T, order=1, mode="constant", cval=0.0)
    w = map_coordinates(m, p[ok].T, order=1, mode="constant", cval=0.0)
    out[np.flatnonzero(ok)] = np.where(w > 1 - 1e-9, v, np.nan)
    return out.reshape(xyz.shape[:-1])
