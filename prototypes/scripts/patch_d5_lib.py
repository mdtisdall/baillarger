"""Work item 7 of docs/plans/patch-outside-in.md (D5: whole profiles matched
over a range of distances): the traces from a level, the dynamic warping of a
pair, the pairs by distance, the weights, the fit and the loop closure.

D5 is D3 (patch_d3_lib) with three changes (the plan's section): whole
profiles matched by a monotone stretch with free ends and no anchor at the
top; pairs over a range of distances; matches measured once, the solve on
the whole field, no rounds. The dynamic warping is written here from the
published descriptions (Hale 2013, dynamic warping; Wheeler 2015, the
simultaneous correlation of many logs), with the plan's settings; nothing is
copied from any code.

The traces (traces_from_level). Gradient lines of the start field τ_start,
coordinate u = −τ_start. One start at each voxel of the patch through which
the level u = START_LEVEL passes: the voxel's u differs from START_LEVEL by at
most half the change of u across the voxel cube along the gradient, |u −
START_LEVEL| ≤ ½ Σ_a |∂u/∂i_a| (per voxel index; the linear reading of "the
cube contains the level"). Each start is traced both ways with
patch_columns.trace (midpoint steps of 0.04 mm on the continued field and its
trilinear gradient): inward (−∇τ) to u = END_DEPTH, the first decrease of u,
or the edge of the field's domain; outward (+∇τ) to u = 0 (τ ≥ 0, the step
kept), the first increase of u, or the edge. The two paths joined at the
start are one path along which u rises; its samples are at u = 0, 0.04, …,
END_DEPTH (patch_columns.first_crossing: the first crossing, linear between
steps), with the raw echoes (trilinear) and the box position there.
Valid: the trace reaches the sample and the three echoes are finite and > 0
there (D3's rule).

The features (patch_d3_lib.features): log echo 1 and 2, each / its SD over
the valid samples. The matched signal of a feature: masked_smooth at SIG_D
(D3's derivative scale), then the central difference along u, valid where
the sample and both neighbours are valid (signal_of).

The match of a pair (v, w) (warp_pairs): lags s on a grid of DL_MM in
[−SMAX, SMAX]; the cost at (u, s) = Σ over the signals (a(u) − b(u + s))², b
linear between its samples, where a(u) and b at both bracketing samples are
valid; elsewhere the neutral cost, the mean of that row's valid costs, and 0
for a row with none. No smoothing of the costs. The path: flatten.dp_lags (the
exact minimum-cost path, lag change per sample at most STRAIN × STEP, i.e. one
lag step: |ds/du| ≤ 0.25), started and ended at any lag (free ends). s_vw(u):
f_w(u + s) ≈ f_v(u), at every sample u of v. Before the first and after the
last sample where the path is on valid samples of both traces, no cost
depends on the lag and the path is decided by dp_lags' tie rule (the lowest
lag), so s is held there at its value at that first or last sample
(hold_ends). Those samples have weight 0; the hold matters only where a read
between two samples touches one of them.

The weights (match_weights): per sample of v, the local correlation of a(u)
and b(u + s(u)) in a Gaussian window of SIG_W (the window's mean removed, as
flatten.shifts does), if positive, times the saturation E / (E + E_ref) of
the gradient energy E (the window's mean of b(u + s)², the matched signal
being the derivative), E_ref the median of E over the valid samples of all
pairs (flatten.pair_weights).

The pairs (pairs_by_distance): the neighbours (two starts that are
26-neighbours on the grid), and for each trace two traces drawn at random
(numpy default_rng(PAIR_SEED)) among those whose start is within
[0.75 D, 1.25 D] in 3D, for each D in PAIR_DISTANCES; each unordered pair
once, the smaller index first. Class 0 = neighbours, 1..4 = the distances.

The fit (fit_d5): D3's unknowns z_v(λ) = λ + r_v(λ) and data rows
(flatten.data_rows: √w (r_w − r_v) = √w s_vw(λ + r_v), s and w read where v's
horizon is), the stiffness along the trace ε (flatten.prior_matrix with the
anchor weight 0: no anchor at the top), and, for μ > 0, D3's smoothness rows
(patch_d3_lib.laplacian_rows on the neighbour pairs). Levels λ_j = LAM_LO +
0.08 j up to LAM_HI (−0.8 to 5.2, the plan's range: without an anchor a top
sample can take a level below 0). N_OUTER outer
passes: build the rows at the current r, CG (line preconditioner, rtol and
maxiter as D3), then the gauge (the mean of r over the traces of each
connected piece of the pair graph is set to 0 at each level), the reversals
counted (1 + dr/dλ ≤ 0), then z made to rise: z_j ← max(z_j, z_{j−1} +
MONO_EPS Δλ) (Wheeler 2015's rule, ε = 0.001). The matches are not computed
again. The gauge after the solve gives the constrained minimiser: a constant
per level on a connected piece changes no data row and no smoothness row, and
adds to the stiffness only its own cost, so the solution already has one
constant for all levels, which the gauge removes. The monotone step then moves
the mean off 0 by an amount that is recorded.

Outside the surface (continued_d5): a D5 field is not 0 at the surface. For
its columns τ is the distance to the surface plus δ = τ_D5 − τ_start at the
nearest tissue voxel, so the continuation has no jump. Only D5's code uses it.

The area of a bundle (bundle_area): per trace, the linear map from the
neighbours' positions at the start level to their positions at u (least
squares in the tangent plane at the start level, at least 4 neighbours that
span it); the area ratio is √det(JᵀJ).

Loop closure (loop_closure): for each set of three traces whose three pairs
are all in the fit, the offset round the loop a → b → c → a at each sample u
of a: u ↦ u + s_ab(u) ↦ … (a pair used against its stored direction is
inverted: u + s(u) rises, since |ds/du| ≤ 0.25 < 1), minus u, where all
three reads are inside and of positive weight.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from scipy.spatial import cKDTree

import patch_columns as PC
import patch_d3_lib as DL
from baillarger import flatten as FL

START_LEVEL = 1.5
END_DEPTH = DL.END_DEPTH          # 4.4
STEP = DL.STEP                    # 0.04
DTAU = DL.DTAU                    # 0.08
SIG_D = 0.16
SIG_W = 0.32
SMAX = 0.8
STRAIN = 0.25
DL_MM = STEP * STRAIN             # 0.01: one lag step per sample at the strain bound
PAIR_DISTANCES = (0.5, 1.0, 2.0, 4.0)
PAIRS_PER_DISTANCE = 2
PAIR_SEED = 20261223
EPS = 0.2
N_OUTER = 5
MONO_EPS = 1e-3
LAM_LO = -SMAX
LAM_HI = END_DEPTH + SMAX
CHUNK = 1024


# ------------------------------------------------------------------ traces

def start_voxels(fc: np.ndarray, grad: np.ndarray, patch: np.ndarray, level: float = START_LEVEL) -> np.ndarray:
    """(m, 3) patch voxels through which the level u = level passes (u =
    −fc; grad per voxel index, patch_columns.voxel_gradient)."""
    u = -fc
    half = 0.5 * np.abs(grad).sum(0)
    with np.errstate(invalid="ignore"):
        m = patch & np.isfinite(u) & np.isfinite(half) & (np.abs(u - level) <= half)
    return np.argwhere(m)


def join(out_tr: dict[str, np.ndarray], in_tr: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """One path per start from the outward trace (reversed) and the inward one:
    (path (n, L, 3), coord (n, L)), NaN-padded; u = −coord rises along it."""
    n = len(in_tr["stop"])
    so, si = out_tr["stop"], in_tr["stop"]
    L = int((so + si).max()) + 1
    path = np.full((n, L, 3), np.nan)
    coord = np.full((n, L), np.nan)
    for i in range(n):
        po = out_tr["path"][i, 1:so[i] + 1][::-1]
        co = out_tr["coord"][i, 1:so[i] + 1][::-1]
        pi = in_tr["path"][i, :si[i] + 1]
        ci = in_tr["coord"][i, :si[i] + 1]
        k = len(co)
        path[i, :k] = po
        coord[i, :k] = co
        path[i, k:k + len(ci)] = pi
        coord[i, k:k + len(ci)] = ci
    return path, coord


def traces_from_level(box: Any, surf: Any, tau: np.ndarray, patch: np.ndarray, level: float = START_LEVEL,
                      end_depth: float = END_DEPTH) -> dict[str, Any]:
    """The traces of a start field (module docstring). Returns the arrays of
    traces.npz."""
    fc = PC.continued("tau", tau, surf)
    grad = PC.voxel_gradient(fc)
    x0 = start_voxels(fc, grad, patch, level).astype(np.float64)
    u = np.round(np.arange(0, end_depth + STEP / 2, STEP), 6)
    out = traces_from_starts(box, surf, fc, grad, x0, u, end_depth, 0.0)
    out["level"] = np.float64(level)
    return out


def traces_from_starts(box: Any, surf: Any, fc: np.ndarray, grad: np.ndarray, x0: np.ndarray, u: np.ndarray,
                       end_in: float, end_out: float) -> dict[str, Any]:
    """Traces of the continued field fc from the starts x0 (box voxels), both
    ways: inward to u = end_in, outward to u = end_out (τ ≥ −end_out), with
    patch_columns.trace's other stops; samples at the coordinates u."""
    A = box.affine[:3, :3]
    phi = surf.phi.astype(np.float64)
    tin = PC.trace(x0, fc, grad, A, -1.0, box.wm, phi, end_in)
    tout = PC.trace(x0, fc, grad, A, +1.0, box.wm, phi, -end_out)
    path, coord = join(tout, tin)
    deep = -coord
    end_depth = end_in
    valid_step = np.isfinite(path[..., 0])
    vals = np.full(path.shape[:2] + (3,), np.nan)
    vals[valid_step] = PC.trilinear([box.echoes[e].astype(np.float64) for e in range(3)], path[valid_step]).T
    E = PC.first_crossing(deep, vals, u)
    X = PC.first_crossing(deep, np.where(valid_step[..., None], path, np.nan), u)
    E[~np.isfinite(X).all(-1)] = np.nan
    codes = {k: i for i, k in enumerate(PC.STOP_REASONS)}
    return dict(start=x0, u=u, echoes=E.astype(np.float32), xyz=X.astype(np.float32),
                path=path.astype(np.float32), coord=coord.astype(np.float32),
                stop_in=tin["stop_reason"], stop_out=tout["stop_reason"], stop_reasons=np.array(PC.STOP_REASONS),
                top_u=deep[np.arange(len(x0)), 0], bottom_u=np.nanmax(deep, 1),
                reached_surface=(tout["stop_reason"] == codes["end"]), end_depth=np.float64(end_depth))


def valid_of(E: np.ndarray, X: np.ndarray) -> np.ndarray:
    out: np.ndarray = np.isfinite(E).all(-1) & np.isfinite(X).all(-1) & (E > 0).all(-1)
    return out


def flat_position(start_xyz: np.ndarray, cols: dict[str, Any], level: float = START_LEVEL, tol: float = 0.1
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Each trace's flat-map position: the uv of the start field's column
    (patch_columns.py's columns of the disc) whose path sample with |u −
    level| ≤ tol is nearest the trace's start in 3D (box voxels). Returns
    (uv (n, 2), distance in voxels)."""
    P = np.asarray(cols["path"], np.float64)
    c = -np.asarray(cols["coord"], np.float64)
    with np.errstate(invalid="ignore"):
        m = np.isfinite(P).all(-1) & (np.abs(c - level) <= tol)
    ci = np.nonzero(m)[0]
    d, j = cKDTree(P[m]).query(start_xyz)
    return np.asarray(cols["uv"], np.float64)[ci[j]], d


def bundle_area(xyz: np.ndarray, u: np.ndarray, nb: np.ndarray, vox: np.ndarray, level: float = START_LEVEL
                ) -> np.ndarray:
    """(N, n) area of the bundle round each trace at each u over its area at
    the start level (module docstring); NaN where fewer than 4 neighbours, or
    neighbours along one line, are there."""
    X = xyz * vox
    k0 = int(np.argmin(np.abs(u - level)))
    N, n = X.shape[:2]
    i = np.concatenate([nb[:, 0], nb[:, 1]])
    j = np.concatenate([nb[:, 1], nb[:, 0]])
    d0 = X[j, k0] - X[i, k0]
    ok0 = np.isfinite(d0).all(1)
    C = np.zeros((N, 3, 3))
    np.add.at(C, i[ok0], d0[ok0][:, :, None] * d0[ok0][:, None, :])
    T = np.linalg.eigh(C)[1][:, :, 1:]                    # the tangent plane at the start level
    a0 = np.einsum("pk,pkt->pt", np.nan_to_num(d0), T[i])
    out = np.full((N, n), np.nan)
    for k in range(n):
        d = X[j, k] - X[i, k]
        ok = ok0 & np.isfinite(d).all(1)
        cnt = np.bincount(i[ok], minlength=N)
        AA, AD = np.zeros((N, 2, 2)), np.zeros((N, 2, 3))
        np.add.at(AA, i[ok], a0[ok][:, :, None] * a0[ok][:, None, :])
        np.add.at(AD, i[ok], a0[ok][:, :, None] * d[ok][:, None, :])
        ev = np.linalg.eigvalsh(AA)
        good = (cnt >= 4) & (ev[:, 0] > 0.05 * ev[:, 1])
        J = np.linalg.solve(AA[good], AD[good])           # (g, 2, 3)
        out[good, k] = np.sqrt(np.maximum(np.linalg.det(J @ J.transpose(0, 2, 1)), 0))
    return out


# ------------------------------------------------------------------ outside the surface

DELTA = "delta.nii.gz"


def continued_d5(tau: np.ndarray, delta: np.ndarray, surf: Any) -> np.ndarray:
    """A D5 field continued outside the surface as the distance plus δ at the
    nearest tissue voxel (patch_columns.continued for the other fields)."""
    from scipy import ndimage as ndi

    dom = np.isfinite(tau)
    fc = PC.continued("tau", tau, surf)
    add = np.isfinite(fc) & ~dom
    ind = ndi.distance_transform_edt(~dom, return_distances=False, return_indices=True)
    fc[add] += delta[tuple(ind[:, add])]
    return fc


# ------------------------------------------------------------------ pairs

def neighbour_pairs(start: np.ndarray) -> np.ndarray:
    """(P, 2) starts that are 26-neighbours on the grid, each once, smaller
    index first."""
    ijk = np.rint(start).astype(np.int64)
    lo = ijk.min(0)
    sh = ijk.max(0) - lo + 3
    idx = -np.ones(tuple(sh), np.int64)
    q = ijk - lo + 1
    idx[tuple(q.T)] = np.arange(len(ijk))
    out = []
    for d in np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing="ij")).reshape(3, -1).T:
        if (d == 0).all():
            continue
        j = idx[tuple((q + d).T)]
        ok = j > np.arange(len(ijk))
        out.append(np.stack([np.flatnonzero(ok), j[ok]], 1))
    return np.unique(np.concatenate(out), axis=0)


def pairs_by_distance(start_mm: np.ndarray, start_vox: np.ndarray, seed: int = PAIR_SEED
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """(pairs (P, 2), class (P,), 3D distance mm (P,), counts)."""
    nb = neighbour_pairs(start_vox)
    rng = np.random.default_rng(seed)
    tree = cKDTree(start_mm)
    N = len(start_mm)
    lists = [nb]
    cls = [np.zeros(len(nb), np.int64)]
    short: dict[str, int] = {}
    for ci, D in enumerate(PAIR_DISTANCES, start=1):
        got = []
        few = 0
        for a in range(0, N, 2000):
            idx = np.arange(a, min(N, a + 2000))
            res = tree.query_ball_point(start_mm[idx], 1.25 * D, return_sorted=False)
            for v, li in zip(idx, res, strict=True):
                li = np.asarray(li, np.int64)
                dd = np.linalg.norm(start_mm[li] - start_mm[v], axis=1)
                li = li[(dd >= 0.75 * D) & (li != v)]
                if len(li) < PAIRS_PER_DISTANCE:
                    few += 1
                if len(li):
                    pick = rng.choice(li, min(PAIRS_PER_DISTANCE, len(li)), replace=False)
                    got.append(np.stack([np.full(len(pick), v), pick], 1))
        g = np.concatenate(got) if got else np.zeros((0, 2), np.int64)
        lists.append(g)
        cls.append(np.full(len(g), ci, np.int64))
        short[f"{D:g}"] = few
    P = np.concatenate(lists)
    C = np.concatenate(cls)
    P = np.sort(P, 1)
    # each unordered pair once: the first occurrence (neighbours first, then shorter distances)
    _, first = np.unique(P, axis=0, return_index=True)
    first = np.sort(first)
    P, C = P[first], C[first]
    dist = np.linalg.norm(start_mm[P[:, 1]] - start_mm[P[:, 0]], axis=1)
    counts = dict(Neighbours=int((C == 0).sum()),
                  **{f"Random_{D:g}mm": int((C == i).sum()) for i, D in enumerate(PAIR_DISTANCES, start=1)},
                  TracesWithFewerThanTwoCandidates=short, Pairs=int(len(P)),
                  DuplicatesRemoved=int(sum(len(x) for x in lists) - len(P)))
    return P, C, dist, counts


def components(pairs: np.ndarray, N: int) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(N, N))
    _, lab = connected_components(A, directed=False)
    out: np.ndarray = lab
    return out


# ------------------------------------------------------------------ the match

def signal_of(F: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The matched signals (nf, N, n): the derivative along u (per sample) of
    each feature smoothed at SIG_D; valid (N, n) where the sample and both
    neighbours are valid."""
    S = FL.masked_smooth(F, M[None], SIG_D / STEP)
    D = np.zeros_like(S)
    D[..., 1:-1] = 0.5 * (S[..., 2:] - S[..., :-2])
    V = np.zeros_like(M)
    V[:, 1:-1] = M[:, 1:-1] & M[:, 2:] & M[:, :-2]
    return np.where(V[None], D, 0.0), V


def warp_pairs(G: np.ndarray, V: np.ndarray, pairs: np.ndarray, chunk: int = CHUNK, log: Any = None
               ) -> np.ndarray:
    """s (P, n) in mm: the match of each pair (module docstring). The lags are
    a whole number of quarter samples, so b is interpolated once on that finer
    grid and read by index."""
    sub = int(round(STEP / DL_MM))
    nl_half = int(round(SMAX / DL_MM))
    lagv = np.arange(-nl_half, nl_half + 1) * DL_MM
    m = int(round(STRAIN * STEP / DL_MM))
    P = len(pairs)
    n = V.shape[1]
    nq = sub * (n - 1) + 1
    i0 = np.minimum(np.arange(nq) // sub, n - 2)
    t = np.arange(nq) / sub - i0
    B = G[..., i0] * (1 - t) + G[..., i0 + 1] * t                       # (nf, N, nq)
    VB = (V[:, i0] | (t >= 1)) & (V[:, i0 + 1] | (t <= 0))
    q = sub * np.arange(n)[:, None] + np.arange(-nl_half, nl_half + 1)[None]   # (n, nl)
    ins = (q >= 0) & (q < nq)
    qc = np.clip(q, 0, nq - 1)
    out = np.zeros((P, n))
    for c0 in range(0, P, chunk):
        p = pairs[c0:c0 + chunk]
        E = np.zeros((len(p), n, lagv.size))
        for f in range(G.shape[0]):
            E += (B[f, p[:, 1]][:, qc] - G[f, p[:, 0]][:, :, None]) ** 2
        OK = VB[p[:, 1]][:, qc] & ins[None] & V[p[:, 0]][:, :, None]
        cnt = OK.sum(2)
        rowmean = np.where(cnt > 0, (E * OK).sum(2) / np.maximum(cnt, 1), 0.0)
        E = np.where(OK, E, rowmean[..., None])
        out[c0:c0 + len(p)] = lagv[FL.dp_lags(E, m)]
        if log and (c0 // chunk) % 20 == 0:
            log(f"  warped {c0 + len(p):,} / {P:,} pairs")
    return out


def hold_ends(S: np.ndarray, VA: np.ndarray) -> np.ndarray:
    """S with the samples before the first and after the last valid sample of
    each pair set to the value there (module docstring); pairs with no valid
    sample unchanged."""
    P, n = S.shape
    has = VA.any(1)
    a = np.where(has, np.argmax(VA, 1), 0)
    b = np.where(has, n - 1 - np.argmax(VA[:, ::-1], 1), n - 1)
    k = np.clip(np.arange(n)[None], a[:, None], b[:, None])
    out: np.ndarray = np.take_along_axis(S, k, 1)
    return out


def match_stats(G: np.ndarray, V: np.ndarray, pairs: np.ndarray, S: np.ndarray, chunk: int = 20000
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ncc, energy, valid) per pair and sample of v, for the weights."""
    from scipy import ndimage as ndi

    sw = SIG_W / STEP

    def win(x: np.ndarray) -> np.ndarray:
        o: np.ndarray = ndi.gaussian_filter1d(x, sw, axis=-1, mode="constant")
        return o

    P, n = S.shape
    z = np.arange(n, dtype=float)
    NC = np.zeros((P, n), np.float32)
    EN = np.zeros((P, n), np.float32)
    VA = np.zeros((P, n), bool)
    Vf = V.astype(float)
    nf = G.shape[0]
    for c0 in range(0, P, chunk):
        p = pairs[c0:c0 + chunk]
        a = G[:, p[:, 0]]
        q = z[None] + S[c0:c0 + chunk] / STEP
        bw, ins = FL.interp_last(G[:, p[:, 1]], q)
        mw, _ = FL.interp_last(Vf[p[:, 1]], q)
        valid = V[p[:, 0]] & ins & (mw > 1 - 1e-9)
        energy = win((bw * bw * valid).sum(0)) / nf
        cnt = np.maximum(win(valid.astype(float)), 1e-6)
        ma = win((a * valid).sum(0)) / cnt / nf
        mb = win((bw * valid).sum(0)) / cnt / nf
        a0 = (a - ma) * valid
        b0 = (bw - mb) * valid
        ncc = win((a0 * b0).sum(0)) / np.sqrt(win((a0 * a0).sum(0)) * win((b0 * b0).sum(0)) + 1e-12)
        NC[c0:c0 + chunk], EN[c0:c0 + chunk], VA[c0:c0 + chunk] = ncc, energy, valid
    return NC, EN, VA


def match_weights(NC: np.ndarray, EN: np.ndarray, VA: np.ndarray, eref: float | None = None
                  ) -> tuple[np.ndarray, float]:
    if eref is None:
        eref = float(np.median(EN[VA]))
    W = FL.pair_weights(NC.astype(np.float64), EN.astype(np.float64), VA, eref)
    return W.astype(np.float32), eref


def matches(F: np.ndarray, M: np.ndarray, pairs: np.ndarray, log: Any = None, eref: float | None = None
            ) -> dict[str, Any]:
    G, V = signal_of(F, M)
    S = warp_pairs(G, V, pairs, log=log)
    NC, EN, VA = match_stats(G, V, pairs, S)
    S = hold_ends(S, VA)
    W, er = match_weights(NC, EN, VA, eref)
    return dict(shift=S.astype(np.float32), weight=W, ncc=NC, energy=EN, valid=VA, energy_ref=er)


def missing_share(VA: np.ndarray, M: np.ndarray, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per pair: the share of its path (all n samples of v's grid) over samples
    missing in either trace, and the same over the samples that v itself has."""
    mv = M[pairs[:, 0]]
    return 1.0 - VA.mean(1), 1.0 - (VA & mv).sum(1) / np.maximum(mv.sum(1), 1)


# ------------------------------------------------------------------ the fit

def levels() -> np.ndarray:
    K = int(round((LAM_HI - LAM_LO) / DTAU)) + 1
    out: np.ndarray = np.round(LAM_LO + np.arange(K) * DTAU, 6)
    return out


def gauge(r: np.ndarray, comp: np.ndarray) -> np.ndarray:
    r = r.copy()
    for c in np.unique(comp):
        m = comp == c
        r[m] -= r[m].mean(0, keepdims=True)
    return r


def make_monotone(z: np.ndarray, dlam: float = DTAU) -> np.ndarray:
    z = z.copy()
    for j in range(1, z.shape[1]):
        z[:, j] = np.maximum(z[:, j], z[:, j - 1] + MONO_EPS * dlam)
    return z


def fit_d5(pairs: np.ndarray, S: np.ndarray, W: np.ndarray, N: int, mu: float, nb_pairs: np.ndarray,
           n_outer: int = N_OUTER, eps: float = EPS, maxiter: int = 3000, rtol: float = 1e-7, log: Any = None
           ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """(λ (K,), r (N, K), info per pass). Module docstring."""
    from scipy.sparse import identity, kron
    from scipy.sparse.linalg import cg

    lam = levels()
    K = len(lam)
    comp = components(pairs, N)
    R = FL.prior_matrix(N, K, eps, 0.0, 0)
    if mu > 0:
        L, _ = DL.laplacian_rows(nb_pairs, N)
        R = (R + mu * kron((L.T @ L).tocsr(), identity(K, format="csr"), format="csr")).tocsr()
    else:
        L = None
    r = np.zeros((N, K))
    info: list[dict[str, Any]] = []
    S = S.astype(np.float64)
    W = W.astype(np.float64)
    for it in range(n_outer):
        Ad, bd, sw = FL.data_rows(pairs, S, W, r, lam, STEP)
        M = (Ad.T @ Ad + R).tocsr()
        rhs = Ad.T @ bd
        dg = M.diagonal().reshape(N, K)
        reg = 1e-6 * float(dg.max())
        pre = FL.line_preconditioner(dg + reg, -(eps**2))
        n_it = [0]

        def cb(_: Any, n_it: list[int] = n_it) -> None:
            n_it[0] += 1

        x, flag = cg(M, rhs, x0=r.ravel(), rtol=rtol, maxiter=maxiter, M=pre, callback=cb)
        rel = float(np.linalg.norm(M @ x - rhs) / max(np.linalg.norm(rhs), 1e-300))
        res = Ad @ x - bd
        den = float(np.sum(sw**2))
        rms = float(np.sqrt(np.sum(res**2) / den)) if den > 0 else 0.0
        r = gauge(x.reshape(N, K), comp)
        z = lam[None] + r
        rv = DL.reversals(z, DTAU)
        bad = (np.diff(z, axis=1) <= 0).sum(0)        # its labels start at level 0; these at LAM_LO
        rv["LevelIntervalsWhereReversed"] = {f"{lam[j]:.2f}": int(bad[j]) for j in np.flatnonzero(bad)}
        zm = make_monotone(z)
        r = zm - lam[None]
        rows_per_trace = np.bincount(np.concatenate([pairs[:, 0], pairs[:, 1]]), minlength=N)
        info.append(dict(outer=it, cg_iters=n_it[0], cg_flag=int(flag), cg_rel_residual=rel, data_rows=int(sw.size),
                         weighted_rms_mm=rms, reversals=rv, gauge_max_abs_mean_after_monotone=float(
                             np.abs(r.mean(0)).max()), preconditioner_diag_shift=reg,
                         traces_in_no_pair=int((rows_per_trace == 0).sum()),
                         smooth_rms=(float(np.sqrt(np.mean((L @ r) ** 2))) if L is not None else None)))
        if log:
            log(f"pass {it}: {sw.size:,} data rows, cg {n_it[0]} (flag {flag}, rel {rel:.2e}), weighted rms "
                f"{rms:.4f}, traces with a reversal {rv['ColumnsWithReversal']}")
    return lam, r, info


def level_support(pairs: np.ndarray, S: np.ndarray, W: np.ndarray, r: np.ndarray, lam: np.ndarray, M: np.ndarray
                  ) -> dict[str, Any]:
    """Per level at the horizons lam + r: the data rows, the traces with a data
    row there, the traces whose horizon is on a valid sample, and the traces
    that the gauge's mean is taken over (each connected piece's, whole: every
    trace has an r at every level)."""
    comp = components(pairs, len(r))
    size = np.bincount(comp)
    q = (lam[None] + r[pairs[:, 0]]) / STEP
    w, ins = FL.interp_last(W, q)
    on = ins & (w > 0)
    m, mi = FL.interp_last(M.astype(float), (lam[None] + r) / STEP)
    out: dict[str, Any] = dict(GaugePieces=int(len(size)), GaugeTracesPerPiece=np.sort(size)[::-1][:10].tolist(), Levels={})
    for j, t in enumerate(lam):
        has = np.zeros(len(r), bool)
        has[pairs[on[:, j]].ravel()] = True
        out["Levels"][f"{t:.2f}"] = dict(DataRows=int(on[:, j].sum()), TracesWithDataRow=int(has.sum()),
                                         TracesOnValidSample=int((mi[:, j] & (m[:, j] > 0.999)).sum()),
                                         TracesInGaugeMean=int(size.sum()))
    return out


def levels_at(z: np.ndarray, lam: np.ndarray, u: np.ndarray) -> np.ndarray:
    """(N, n): λ with z_v(λ) = u (z made monotone first), NaN outside the
    horizons' range at both ends (no clamping at the top)."""
    zm = np.maximum.accumulate(z, axis=1)
    out = np.full((z.shape[0], len(u)), np.nan)
    for v in range(z.shape[0]):
        out[v] = np.interp(u, zm[v], lam, left=np.nan, right=np.nan)
    return out


# ------------------------------------------------------------------ loop closure

def triangles(pairs: np.ndarray, N: int) -> np.ndarray:
    """(T, 3) a < b < c with (a, b), (b, c), (a, c) all pairs."""
    from scipy.sparse import csr_matrix

    A = csr_matrix((np.ones(len(pairs), np.int8), (pairs[:, 0], pairs[:, 1])), shape=(N, N))
    out = []
    indptr, ind = A.indptr, A.indices
    nbr = [set(ind[indptr[i]:indptr[i + 1]].tolist()) for i in range(N)]
    for a in range(N):
        na = sorted(nbr[a])
        for b in na:
            for c in nbr[b] & nbr[a]:
                out.append((a, b, c))
    return np.array(out, np.int64).reshape(-1, 3)


def _forward(S: np.ndarray, W: np.ndarray, p: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """u ↦ u + s(u) for the stored pairs p at positions x (sample index units
    on the pair's first trace); (positions on the second, ok)."""
    s, ins = FL.interp_last(S[p], x)
    w, _ = FL.interp_last(W[p], x)
    return x + s / STEP, ins & (w > 0)


def _backward(S: np.ndarray, W: np.ndarray, p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The inverse of _forward: x with x + s(x) = y (linear between samples of
    the rising map)."""
    n = S.shape[1]
    grid = np.arange(n, dtype=float)
    out = np.full(y.shape, np.nan)
    ok = np.zeros(y.shape, bool)
    for i, pi in enumerate(p):
        f = grid + S[pi] / STEP
        x = np.interp(y[i], f, grid, left=np.nan, right=np.nan)
        out[i] = x
        good = np.isfinite(x)
        w = np.interp(np.where(good, x, 0.0), grid, W[pi])
        ok[i] = good & (w > 0)
    return out, ok


def loop_closure(pairs: np.ndarray, S: np.ndarray, W: np.ndarray, tri: np.ndarray, chunk: int = 20000
                 ) -> np.ndarray:
    """(T, n) offset round each loop a → b → c → a, in mm, at each sample of a
    (NaN where a read is outside or of weight 0)."""
    key = {(int(a), int(b)): i for i, (a, b) in enumerate(pairs)}
    n = S.shape[1]
    out = np.full((len(tri), n), np.nan)
    x0 = np.broadcast_to(np.arange(n, dtype=float), (min(chunk, len(tri)), n))
    for c0 in range(0, len(tri), chunk):
        t = tri[c0:c0 + chunk]
        k = len(t)
        pab = np.array([key[(a, b)] for a, b, _ in t])
        pbc = np.array([key[(b, c)] for _, b, c in t])
        pac = np.array([key[(a, c)] for a, _, c in t])
        x = x0[:k]
        y1, o1 = _forward(S, W, pab, x)
        y2, o2 = _forward(S, W, pbc, np.where(np.isfinite(y1), y1, 0.0))
        y3, o3 = _backward(S, W, pac, np.where(np.isfinite(y2), y2, -1e9))
        ok = o1 & o2 & o3
        out[c0:c0 + k] = np.where(ok, (y3 - x) * STEP, np.nan)
    return out
