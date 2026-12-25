"""Where the contact of the white surface with the cortex is not a plain sheet:
its handles, its small pieces and its border loops, for review
(docs/formats/wm-sites.md, The contact's sites).

The contact (baillarger.white_surf, contact) is the part of the surface between
the WM mask and the cortex label. On a segmentation without the topology
correction it has the abnormalities of the labels. baillarger.wm_sites writes
them as rows of the review queue; nothing here changes a label.

Handles. handle_walls runs baillarger.handles.remove_handles on the mask and
keeps its moves as walls, without applying them: each wall is a set of voxels
that takes a handle out of the solid if it changes phase (a fill becomes WM, a
cut becomes not WM). Most handles of the solid are no handle of the contact: a
tunnel of outside medium only gives the contact a hole. A wall belongs to the
contact if the loop round it runs in the contact. The rim of a wall is where
that loop runs: for a fill, the wall's voxels next to the mask; for a cut, the
voxels outside the mask next to the wall. A wall whose rim is all cortex label
is a site. Most such walls take a handle out of the contact; some close a small
hole in it. Both are defects of the labels for a person to judge, so they are not
told apart.

The list is checked: the walls are applied to a copy of the labels, and the
handles of the new contact are counted. If some are left, the walls with part of
their rim in the cortex are added in order, the largest part first, and the
walls at which the count falls are kept. The search adds 1, 2, 4, ... walls and
then bisects: a wall with little cortex on its rim can make a handle of the
contact, so the count can rise again with more walls. The handles that are still
left then are returned as a number: no wall shows where they are.

Pieces and border loops. sheet_parts finds the pieces of the contact besides the
largest, and the loops of the largest piece's border.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from baillarger.handles import Move, kuhn_structure, remove_handles
from baillarger.labels import CORTEX_LABEL, FILLED_LABELS, WM_LABEL
from baillarger.mesh import (
    edge_points,
    marching_tetrahedra_blocks,
    split_pinches,
    topology,
)
from baillarger.mesh_smoothing import pieces
from baillarger.white_dseg import cavities, relabel_cuts

type Float = npt.NDArray[np.float64]
type Int = npt.NDArray[np.int64]
type Bool = npt.NDArray[np.bool_]
type Labels = npt.NDArray[np.integer[Any]]

#: one voxel of a handle site's wall: its linear index (C order of the grid) and
#: the rank of its site
WALL_DTYPE = np.dtype([("index", "<i8"), ("site", "<i4")])


@dataclass(frozen=True)
class Wall:
    """A wall of remove_handles at the contact: kind cut or fill, its voxels
    (n, 3) on the grid, and the part of its rim with the cortex label."""

    kind: str
    voxels: Int
    cortex: float


@dataclass(frozen=True)
class HandleWalls:
    """The walls at the contact (module docstring), the number of the contact's
    handles, and the number left when every wall of walls changes phase."""

    walls: list[Wall]
    handles: int
    left: int


def rim_cortex(mask: Bool, cortex: Bool, move: Move) -> float:
    """The part of the wall's rim (module docstring) that has the cortex
    label, 0 to 1."""
    lo = np.maximum(move.voxels.min(0) - 1, 0)
    box = tuple(
        slice(int(a), int(b) + 2) for a, b in zip(lo, move.voxels.max(0), strict=True)
    )
    m = mask[box]
    w = np.zeros(m.shape, bool)
    w[tuple((move.voxels - lo).T)] = True
    if move.kind == "fill":
        rim = w & ndi.binary_dilation(m & ~w, kuhn_structure())
    else:
        rim = ndi.binary_dilation(w, kuhn_structure()) & ~w & ~m
    return float(cortex[box][rim].mean()) if rim.any() else 0.0


def contact_handles(labels: Labels, hemi: str) -> int:
    """The handles of the contact of the labels' white surface, over all its
    pieces."""
    mask = np.pad(np.isin(labels, FILLED_LABELS[hemi]), 1)
    cortex = np.pad(labels == CORTEX_LABEL[hemi], 1)
    v, f, b = marching_tetrahedra_blocks(mask.astype(np.float32), 0.5, dtype=np.float32)
    at = np.zeros(len(v), bool)
    for q in edge_points(b.vertex_key, mask.shape):
        at |= cortex[tuple(q.T)]
    fc, src = split_pinches(f[at[f].all(axis=1)], len(v))
    return int(topology(fc, len(src))["genus"]) if len(fc) else 0


def handle_walls(
    labels: Labels, hemi: str, voxel_mm: npt.ArrayLike, verified: Bool | None = None
) -> HandleWalls:
    """The walls at the contact (module docstring), the fills with
    fewest voxels first, then the cuts. verified: the edited voxels, as for
    remove_handles."""
    m = np.isin(labels, FILLED_LABELS[hemi])
    if not m.any():
        return HandleWalls([], 0, 0)
    lo = np.array(
        [np.flatnonzero(m.any(axis=a)).min() for a in ((1, 2), (0, 2), (0, 1))]
    )
    hi = np.array(
        [np.flatnonzero(m.any(axis=a)).max() for a in ((1, 2), (0, 2), (0, 1))]
    )
    lo = np.maximum(lo - 2, 0)
    box = tuple(slice(int(p), int(q) + 3) for p, q in zip(lo, hi, strict=True))
    a, m = labels[box], m[box]
    total = contact_handles(a, hemi)
    if not total:
        return HandleWalls([], 0, 0)
    cortex = a == CORTEX_LABEL[hemi]
    moves = remove_handles(
        m | cavities(m), None if verified is None else verified[box]
    ).moves
    share = [rim_cortex(m, cortex, mv) for mv in moves]

    def left(ks: list[int]) -> int:
        """The contact's handles when the walls ks change phase."""
        out = a.copy()
        cut = np.zeros(a.shape, bool)
        for k in ks:
            w = tuple(moves[k].voxels.T)
            cut[w] = moves[k].kind == "cut"
            if moves[k].kind == "fill":
                out[w] = WM_LABEL[hemi]
        if cut.any():
            donor = ~np.isin(out, FILLED_LABELS[hemi]) & ~cut
            relabel_cuts(out, cut, donor, voxel_mm)
        return contact_handles(out, hemi)

    whole = [k for k, s in enumerate(share) if s == 1]
    part = sorted(
        (k for k, s in enumerate(share) if 0 < s < 1), key=lambda k: (-share[k], k)
    )
    now = left(whole) if whole else total
    found, n0 = list(whole), 0
    while now and n0 < len(part):
        # the first n walls of part leave fewer handles than now; a0 do not
        a0, n, step = n0, n0, 1
        got = now
        while got >= now and n < len(part):
            a0, n, step = n, min(n0 + step, len(part)), 2 * step
            got = left(whole + part[:n])
        if got >= now:
            break
        fewer = got
        while n - a0 > 1:
            mid = (a0 + n) // 2
            got = left(whole + part[:mid])
            if got < now:
                n, fewer = mid, got
            else:
                a0 = mid
        found.append(part[n - 1])
        now, n0 = fewer, n
    walls = [
        Wall(moves[k].kind, np.asarray(moves[k].voxels, np.int64) + lo, share[k])
        for k in found
    ]
    walls.sort(key=lambda w: (w.kind != "fill", len(w.voxels), tuple(w.voxels[0])))
    return HandleWalls(walls, total, left(found) if len(found) > len(whole) else now)


def nearest(points: npt.NDArray[np.floating[Any]] | Int) -> int:
    """The row of points (n, 3) nearest their mean."""
    p = np.asarray(points, np.float64)
    return int(np.argmin(((p - p.mean(0)) ** 2).sum(1)))


@dataclass(frozen=True)
class SheetPart:
    """A small piece of the contact, or a border loop of its main piece: a
    vertex of the surface at its middle (the vertex nearest the mean of its
    vertices), its area (mm^2, 0 for a loop), the length of its border (mm) and
    the labels on the other side of its border, the commonest first."""

    vertex: int
    area_mm2: float
    length_mm: float
    beyond: tuple[int, ...]


def sheet_parts(
    v_mm: Float, faces: Int, on: Bool, outer: Int, cortex: int
) -> tuple[list[SheetPart], list[SheetPart]]:
    """The contact (the faces on of the surface (v_mm, faces)): its pieces but the
    one with the largest area, the largest first; and the border loops of that
    main piece, the shortest first. Parts that touch at a single vertex are not
    joined (baillarger.mesh.split_pinches). outer: per vertex, the label of the
    voxel outside the mask on its grid edge; the labels on the other side of a
    border are those of the faces next to it, without the label cortex."""
    f = faces[on]
    if not len(f):
        return [], []
    # per vertex of the border, the labels of the other faces' vertices
    at_border = np.zeros(len(v_mm), bool)
    at_border[f] = True
    fo = faces[~on]
    fo = fo[at_border[fo].any(axis=1)]
    a = np.repeat(fo, 3, axis=1).ravel()
    b = outer[np.tile(fo, (1, 3)).ravel()]
    keep = at_border[a] & (b != cortex)
    a, b = a[keep], b[keep]
    order = np.argsort(a, kind="stable")
    a, b = a[order], b[order]

    def beyond(q: Int) -> tuple[int, ...]:
        """The labels on the other side at the surface's vertices q."""
        q = np.unique(q)
        s, e = np.searchsorted(a, q), np.searchsorted(a, q, side="right")
        got = np.concatenate([b[i:j] for i, j in zip(s, e, strict=True)])
        u, n = np.unique(got, return_counts=True)
        return tuple(int(x) for x in u[np.argsort(-n, kind="stable")])

    g, src = split_pinches(f, len(v_mm))
    vlab, flab = pieces(g, len(src))
    p = np.asarray(v_mm, np.float64)
    e1, e2 = p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]
    area = np.bincount(flab, 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1))
    main = int(np.argmax(area))
    # the border's edges, between vertices of the split mesh
    n = len(src)
    e = np.sort(np.concatenate([g[:, [0, 1]], g[:, [1, 2]], g[:, [2, 0]]]), 1)
    key, cnt = np.unique(e[:, 0] * n + e[:, 1], return_counts=True)
    rim = np.stack(np.divmod(key[cnt == 1], n), 1)
    length = np.linalg.norm(p[src[rim[:, 0]]] - p[src[rim[:, 1]]], axis=1)
    border = np.bincount(vlab[rim[:, 0]], length, minlength=len(area))

    def groups(lab: Int, ids: Int, k: int) -> list[Int]:
        """Per label 0 to k - 1, the ids with that label."""
        order = np.argsort(lab, kind="stable")
        return np.split(ids[order], np.cumsum(np.bincount(lab, minlength=k))[:-1])

    off = np.flatnonzero((vlab >= 0) & (vlab != main))
    small = [
        SheetPart(int(q[nearest(p[q])]), float(area[k]), float(border[k]), beyond(q))
        for k, ids in enumerate(groups(vlab[off], off, len(area)))
        if len(ids)
        for q in [src[ids]]
    ]
    small.sort(key=lambda s: (-s.area_mm2, s.vertex))
    at = vlab[rim[:, 0]] == main
    rim, length = rim[at], length[at]
    loops = []
    if len(rim):
        used, ij = np.unique(rim, return_inverse=True)
        ij = ij.reshape(-1, 2)
        A = sparse.coo_matrix((np.ones(len(ij), np.int8), ij.T), shape=(len(used),) * 2)
        k, lab = connected_components(A, directed=False)
        total = np.bincount(lab[ij[:, 0]], length, minlength=k)
        for mm, ids in zip(total, groups(lab.astype(np.int64), used, k), strict=True):
            q = src[ids]
            loops.append(SheetPart(int(q[nearest(p[q])]), 0.0, float(mm), beyond(q)))
    loops.sort(key=lambda s: (s.length_mm, s.vertex))
    return small, loops
