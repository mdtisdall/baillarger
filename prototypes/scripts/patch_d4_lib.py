"""Work item 5 of docs/plans/patch-outside-in.md (D4: τ as a field, with
contrast compared between places): what D4's scripts share.

This file has the parts that the opening check needs (no solver): the
domain, the features on the grid, the local profiles of the first data form
and its raw step.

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
