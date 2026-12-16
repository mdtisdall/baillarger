"""Triangle meshes of level sets: marching tetrahedra, the interpolant it
contours, mesh topology, and a VTK writer.

Marching tetrahedra works on one fixed tetrahedralization of the voxel grid.
Each cube of 8 grid points is split into 6 tetrahedra around its main diagonal
(the Kuhn / Freudenthal split, the same in every cube, so neighbouring cubes
share faces). On a tetrahedron the field is linear, so the level set is one
triangle or one quad, with vertices on the edges whose ends straddle the
level. The surface is exactly the level set of one piecewise-linear
interpolant of the field (pl_sample): level sets at different levels cannot
cross, and none crosses itself. Marching cubes does not have this property:
its triangles depend on choices made per cube and per level.

Vertices are shared between triangles through their grid edge, so the mesh is
welded. Triangles are oriented so that their normals point toward increasing
field values.
"""

import itertools
import os
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from scipy import sparse
from scipy.sparse.csgraph import connected_components

if TYPE_CHECKING:
    from baillarger.backend import Device
    from baillarger.blocks import Source

type Float = npt.NDArray[np.float64]
type Int = npt.NDArray[np.int64]


def _kuhn_tets() -> npt.NDArray[np.int_]:
    # corner offsets of each tetrahedron: (0,0,0), +e_a, +e_a+e_b, (1,1,1) for
    # each order of the axes
    tets = []
    for perm in itertools.permutations(range(3)):
        c = [np.zeros(3, int)]
        for ax in perm:
            nxt = c[-1].copy()
            nxt[ax] = 1
            c.append(nxt)
        tets.append(np.array(c))
    return np.array(tets)  # (6, 4, 3)


_TETS = _kuhn_tets()

#: the triangles of each case: (number of positive corners, edge pairs of
#: each triangle), corners sorted positive first
_CASES = (
    (1, [[(0, 1), (0, 2), (0, 3)]]),
    (3, [[(3, 0), (3, 1), (3, 2)]]),
    (2, [[(0, 2), (0, 3), (1, 3)], [(0, 2), (1, 3), (1, 2)]]),
)


def _flip_table() -> npt.NDArray[np.bool_]:
    """flip[tet, pattern, k]: whether triangle k of a tetrahedron of _TETS
    with corner sign pattern (bit i: corner i positive) must be reversed for
    its normal to point toward increasing F. In a linear field the level set
    is a plane perpendicular to the gradient, and the triangle's vertices lie
    on fixed edges, so the answer depends only on the tetrahedron and the
    signs, never on the values: it is computed here once, from generic
    values in float64, and marching_tetrahedra looks it up, so that its
    triangles do not depend on the precision of its arithmetic."""
    out = np.zeros((6, 16, 2), bool)
    for ty in range(6):
        P = _TETS[ty].astype(np.float64)
        for pat in range(1, 15):
            sgn = np.array([(pat >> i) & 1 for i in range(4)], bool)
            val = np.where(sgn, 1.0 + 0.1 * np.arange(4), -1.0 - 0.13 * np.arange(4))
            order = np.argsort(~sgn, kind="stable")
            o_pos, o_val = P[order], val[order]
            g = np.linalg.solve(P[1:] - P[:1], val[1:] - val[:1])
            for n_pos, pairs_list in _CASES:
                if n_pos != sgn.sum():
                    continue
                for k, pairs in enumerate(pairs_list):
                    q = [
                        o_pos[a]
                        + o_val[a] / (o_val[a] - o_val[b]) * (o_pos[b] - o_pos[a])
                        for a, b in pairs
                    ]
                    nrm = np.cross(q[1] - q[0], q[2] - q[0])
                    out[ty, pat, k] = float(nrm @ g) < 0
    return out


_FLIP = _flip_table()


#: cells per side of a block in marching_tetrahedra
BLOCK = 64


def marching_tetrahedra(
    F: "npt.ArrayLike | Source",
    level: float,
    block: int = BLOCK,
    dtype: npt.DTypeLike = np.float64,
    device: "Device | None" = None,
) -> tuple[Float, Int]:
    """Level set {F = level} of the piecewise-linear interpolant of F (3D
    array) on the Kuhn tetrahedralization. Returns vertices (voxel coordinates)
    and faces, in block order (marching_tetrahedra_blocks)."""
    v, f, _ = marching_tetrahedra_blocks(F, level, block, dtype, device)
    return v, f


@dataclass(frozen=True)
class MeshBlocks:
    """The block index of a mesh in block order: per block that the level
    crosses, its first cell and its vertex and face ranges [start, stop)."""

    #: block size, cells a side
    cells: int
    #: (k, 3) first cell of each block, voxel coordinates of the grid
    origin: Int
    vertex_start: Int
    vertex_stop: Int
    face_start: Int
    face_stop: Int
    #: (n,) each vertex's grid edge (edge_key); the same vertex keeps its key
    #: when the mesh is made again, wherever the surface did not change
    vertex_key: Int


def edge_key(low: npt.ArrayLike, step: npt.ArrayLike) -> Int:
    """The key of the Kuhn edges from grid points with linear index low (C
    order) to low + step, step (n, 3) one of the 7 nonzero vectors of
    {0, 1}^3 (every Kuhn edge, from its lower end): low * 7 + d with
    d = 4 step_i + 2 step_j + step_k - 1. Its largest value is about 7 times
    the number of grid points, so int64 holds it for any grid (a key of the
    two ends' indices, about the square of that, would not past 3e9
    points); and keys sort as by (low, high end)."""
    st = np.asarray(step, np.int64)
    d = 4 * st[..., 0] + 2 * st[..., 1] + st[..., 2] - 1
    out: Int = np.asarray(low, np.int64) * 7 + d
    return out


def edge_points(key: npt.ArrayLike, shape: tuple[int, ...]) -> tuple[Int, Int]:
    """The two grid points (n, 3), lower then upper, of each vertex key
    (edge_key) on a grid of shape."""
    k = np.asarray(key, np.int64)
    low, d = np.divmod(k, 7)
    d = d + 1
    a = np.stack(np.unravel_index(low, shape), 1).astype(np.int64)
    step = np.stack([(d >> 2) & 1, (d >> 1) & 1, d & 1], 1)
    return a, a + step


def marching_tetrahedra_blocks(
    F: "npt.ArrayLike | Source",
    level: float,
    block: int = BLOCK,
    dtype: npt.DTypeLike = np.float64,
    device: "Device | None" = None,
    only: "npt.ArrayLike | None" = None,
) -> tuple[Float, Int, MeshBlocks]:
    """marching_tetrahedra and its block index.

    The cells are taken in blocks of block cells a side, so that the work
    arrays scale with one block's surface, not the whole grid's; a block
    whose grid points are all on one side of the level is skipped. A vertex
    is keyed by its grid edge in the whole grid and computed from the edge's
    ends in a fixed order, so the blocks join exactly: the surface does not
    depend on block, only the order of its vertices and faces does.

    Order: blocks in Morton (Z) order of their indices (first cell / block,
    baillarger.blocks.morton); the faces block by block
    (each face comes from one cell); the vertices by the first block that
    makes them (their owner), then by edge key. A block's faces use its own
    vertices and some of earlier neighbouring blocks.

    The arithmetic is in dtype (float32 for the white mesh, as on a GPU;
    float64 is the reference): the field minus the level and the crossing
    points. The triangles and their orientation follow from the corners'
    signs alone (_FLIP), so they are the same in either precision; a shared
    vertex is computed the same way in every block, so the blocks join
    exactly in either.

    F is an array, or a baillarger.blocks.Source, read block by block.

    device (baillarger.backend): numpy (None, the default) or a PyTorch
    device, which works in float32 (baillarger.mesh_torch.march_block):
    the same triangles, vertices within float32 rounding of numpy's.

    only (k, 3): march only these block indices (a re-march of the blocks that a local
    change of F touches). The result is the mesh of those blocks alone, in the same
    order: each block's faces and vertices are those of a full march, and its vertices
    keep their edge keys, but a vertex is owned by the first of these blocks that uses
    it. Indices off the grid of blocks are ignored.
    """
    dt = np.dtype(dtype)
    tdev = None if device is None or device.is_numpy else device.torch
    if tdev is not None and dt != np.float32:
        raise ValueError("a PyTorch device works in float32")
    import torch

    from baillarger.blocks import ArraySource, BlockReader, Source
    from baillarger.mesh_torch import march_block

    # a block's cells need the grid points up to one past them
    src: Source = F if hasattr(F, "read") else ArraySource(F)  # type: ignore[assignment]
    reader = BlockReader(src, block, 0, 1, device)
    shape = reader.shape
    vkeys, verts, faces, origins = [], [], [], []
    n_verts = 0
    if only is None:
        todo: Iterable[tuple[int, ...]] = reader.indices()
    else:
        from baillarger.blocks import morton

        q = np.unique(np.asarray(only, np.int64).reshape(-1, 3), axis=0)
        q = q[np.all((q >= 0) & (q < np.asarray(reader.grid)), axis=1)]
        q = q[np.argsort(morton(q), kind="stable")]
        todo = [tuple(int(x) for x in r) for r in q]
    for ijk in todo:
        blk, o = reader.read(ijk)
        v: npt.NDArray[np.floating[Any]]
        if isinstance(blk, torch.Tensor):
            Gt = blk.to(torch.float32) - float(level)
            Gt[Gt == 0] = 1e-12  # no grid point exactly on the level
            post = Gt > 0
            if bool(post.all()) or not bool(post.any()):
                continue
            k, v, f = march_block(Gt, o, shape)
        else:
            G = np.asarray(blk, dt) - np.asarray(level, dt)
            G[G == 0] = 1e-12  # no grid point exactly on the level
            pos = G > 0
            if pos.all() or not pos.any():
                continue
            k, v, f = _march_block(G, pos, o, shape)
        if not len(f):
            continue
        vkeys.append(k)
        verts.append(v)
        faces.append(f + n_verts)
        origins.append(tuple(int(x) for x in o))
        n_verts += len(k)
    z = np.zeros(0, np.int64)
    if not faces:
        return (
            np.zeros((0, 3), dt),
            np.zeros((0, 3), np.int64),
            MeshBlocks(block, np.zeros((0, 3), np.int64), z, z, z, z, z),
        )
    keys = np.concatenate(vkeys)
    _, first, inv = np.unique(keys, return_index=True, return_inverse=True)
    # order the vertices by their first occurrence: owner block, then key
    order = np.argsort(first, kind="stable")
    new = np.empty(len(first), np.int64)
    new[order] = np.arange(len(first))
    out_v: Float = np.concatenate(verts)[first[order]].astype(dt, copy=False)
    out_f: Int = new[inv[np.concatenate(faces)]]
    owner = np.repeat(np.arange(len(vkeys)), [len(k) for k in vkeys])[first[order]]
    nv = np.bincount(owner, minlength=len(vkeys))
    nf = np.array([len(f) for f in faces])
    vstop, fstop = np.cumsum(nv), np.cumsum(nf)
    blocks = MeshBlocks(
        block,
        np.array(origins, np.int64).reshape(-1, 3),
        vstop - nv,
        vstop,
        fstop - nf,
        fstop,
        keys[first[order]],
    )
    return out_v, out_f, blocks


def _march_block(
    G: Float,
    pos: npt.NDArray[np.bool_],
    origin: npt.NDArray[np.int_],
    shape: tuple[int, ...],
) -> tuple[npt.NDArray[np.int64], Float, Int]:
    """One block of marching_tetrahedra: G is F - level on the block's grid
    points (one more than its cells a side), pos = G > 0, origin the block's
    first grid point. Returns the block's vertex keys (grid-edge keys of the
    whole grid, unique), vertices (whole-grid voxel coordinates) and faces
    (indices into them)."""
    nx, ny, nz = G.shape
    _, NY, NZ = shape
    # cells whose 8 corners do not all have the same sign
    c = [
        pos[i : nx - 1 + i, j : ny - 1 + j, k : nz - 1 + k]
        for i in (0, 1)
        for j in (0, 1)
        for k in (0, 1)
    ]
    anyp = np.logical_or.reduce(c)
    allp = np.logical_and.reduce(c)
    cells = np.argwhere(anyp & ~allp)  # (M, 3), block coordinates
    corners = cells[:, None, None, :] + _TETS[None]  # (M, 6, 4, 3)
    corners = corners.reshape(-1, 4, 3)
    ty = np.tile(np.arange(6), len(cells))  # which of _TETS
    val = G[corners[..., 0], corners[..., 1], corners[..., 2]]  # (T, 4)
    corners = corners + origin  # whole-grid coordinates
    lin = (corners[..., 0].astype(np.int64) * NY + corners[..., 1]) * NZ + corners[
        ..., 2
    ]
    sgn = val > 0
    npos = sgn.sum(1)
    keep = (npos > 0) & (npos < 4)
    corners, lin, val, sgn, npos, ty = (
        corners[keep],
        lin[keep],
        val[keep],
        sgn[keep],
        npos[keep],
        ty[keep],
    )
    pat = sgn.astype(np.int64) @ np.array([1, 2, 4, 8])
    order = np.argsort(~sgn, axis=1, kind="stable")  # positive corners first
    r = np.arange(len(lin))[:, None]
    o_lin, o_val, o_pos = lin[r, order], val[r, order], corners[r, order]

    def edge(
        a: int, b: int, rows: npt.NDArray[np.intp]
    ) -> tuple[npt.NDArray[np.int64], Float]:
        """Edge keys and points between corners a and b (indices into the
        sorted corners), each point computed from the edge's lower-key end,
        so that every tetrahedron and block gives the same bits."""
        la, lb = o_lin[rows, a], o_lin[rows, b]
        sw = la > lb
        va = np.where(sw, o_val[rows, b], o_val[rows, a])
        vb = np.where(sw, o_val[rows, a], o_val[rows, b])
        ia = np.where(sw[:, None], o_pos[rows, b], o_pos[rows, a])
        ib = np.where(sw[:, None], o_pos[rows, a], o_pos[rows, b])
        key = edge_key(np.minimum(la, lb), ib - ia)
        pa, pb = ia.astype(G.dtype), ib.astype(G.dtype)
        t = (va / (va - vb))[:, None]
        return key, pa + t * (pb - pa)

    tri_keys, tri_pts, tri_flip = [], [], []
    for n_pos, pairs_list in _CASES:
        rows = np.where(npos == n_pos)[0]
        if not len(rows):
            continue
        for k, pairs in enumerate(pairs_list):
            ks, ps = zip(*[edge(a, b, rows) for a, b in pairs], strict=True)
            tri_keys.append(np.stack(ks, 1))
            tri_pts.append(np.stack(ps, 1))
            tri_flip.append(_FLIP[ty[rows], pat[rows], k])
    keys = np.concatenate(tri_keys)  # (nT, 3)
    pts = np.concatenate(tri_pts)  # (nT, 3, 3)
    # orientation: normals toward increasing F, from the table (by the signs
    # alone, so the triangles are the same in any precision); a triangle whose
    # vertices round together (the level within rounding of a grid point) is
    # kept: its connections are right, only its area is zero
    flip = np.concatenate(tri_flip)
    keys[flip] = keys[flip][:, [0, 2, 1]]
    pts[flip] = pts[flip][:, [0, 2, 1]]
    uk, first, inv = np.unique(keys.ravel(), return_index=True, return_inverse=True)
    verts: Float = pts.reshape(-1, 3)[first]
    return uk, verts, inv.reshape(-1, 3).astype(np.int64)


def pl_sample(F: npt.ArrayLike, pts: npt.ArrayLike) -> Float:
    """The piecewise-linear interpolant that marching_tetrahedra contours, at
    points (N, 3) in voxel coordinates.

    In each cube, with the fractional coordinates sorted u_a >= u_b >= u_c,
    f = (1 - u_a) f000 + (u_a - u_b) f(e_a) + (u_b - u_c) f(e_a + e_b)
    + u_c f111. Points outside the grid are clamped to it.
    """
    Fa = np.asarray(F, np.float64)
    hi = np.array(Fa.shape) - 1
    p = np.clip(np.asarray(pts, np.float64), 0, hi - 1e-9)
    base = np.floor(p).astype(int)
    u = p - base
    order = np.argsort(-u, axis=1)
    us = np.take_along_axis(u, order, 1)
    r = np.arange(len(p))
    c1 = base.copy()
    c1[r, order[:, 0]] += 1
    c2 = c1.copy()
    c2[r, order[:, 1]] += 1
    c3 = base + 1

    def val(c: npt.NDArray[np.int_]) -> Float:
        return Fa[c[:, 0], c[:, 1], c[:, 2]]

    out: Float = (
        (1 - us[:, 0]) * val(base)
        + (us[:, 0] - us[:, 1]) * val(c1)
        + (us[:, 1] - us[:, 2]) * val(c2)
        + us[:, 2] * val(c3)
    )
    return out


def topology(faces: npt.NDArray[np.integer[Any]], nv: int) -> dict[str, Any]:
    """Components, boundary loops, Euler characteristic and genus of a triangle
    mesh with nv vertices, and the number of edges with more than two faces
    (nonmanifold_edges)."""
    e = np.sort(
        np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1
    )
    n = max(nv, 1)
    key, cnt = np.unique(e[:, 0].astype(np.int64) * n + e[:, 1], return_counts=True)
    eu = np.stack([key // n, key % n], 1)
    used = np.unique(faces)
    A = sparse.coo_matrix(
        (np.ones(len(eu), np.int8), (eu[:, 0], eu[:, 1])), shape=(nv, nv)
    )
    _, lab = connected_components(A, directed=False)
    bd = eu[cnt == 1]
    B = sparse.coo_matrix(
        (np.ones(len(bd), np.int8), (bd[:, 0], bd[:, 1])), shape=(nv, nv)
    )
    _, blab = connected_components(B, directed=False)
    loops = len(np.unique(blab[np.unique(bd)])) if len(bd) else 0
    comps = len(np.unique(lab[used]))
    chi = len(used) - len(eu) + len(faces)
    return dict(
        components=comps,
        boundary_loops=loops,
        chi=int(chi),
        genus=(2 * comps - chi - loops) / 2,
        nonmanifold_edges=int((cnt > 2).sum()),
    )


def split_pinches(f: npt.NDArray[np.integer[Any]], nv: int) -> tuple[Int, Int]:
    """The mesh f (nv vertices, at most two faces an edge) with each fan of
    faces round a vertex its own vertex, so that the mesh touches itself at no
    vertex: the faces, and per new vertex the old one. The first nv vertices
    keep their numbers. Only a vertex on the boundary can have more than one
    fan in a part of a manifold mesh. topology counts a piece that touches itself
    at a vertex as joined there, with half a handle for the touch, and two
    pieces that touch as one. It counts the split mesh by its faces' shared
    edges alone, with a whole number of handles."""
    out: Int = np.array(f, np.int64, order="C")  # written through a flat view
    src: Int = np.arange(nv, dtype=np.int64)
    if not len(f):
        return out, src
    # edge q of the mesh: from corner q of f.ravel() to the next of its face
    q = np.arange(f.size)
    nxt = q - q % 3 + (q + 1) % 3
    v = out.flatten()
    lo, hi = np.minimum(v, v[nxt]), np.maximum(v, v[nxt])
    order = np.argsort(lo * nv + hi, kind="stable")
    key = (lo * nv + hi)[order]
    new = np.r_[True, key[1:] != key[:-1]]
    single = order[new & np.r_[new[1:], True]]
    rim = np.zeros(nv, bool)
    rim[lo[single]] = rim[hi[single]] = True
    cor = np.flatnonzero(rim[v])  # the corners at boundary vertices
    num = np.full(f.size, -1, np.int64)
    num[cor] = np.arange(len(cor))
    a, b = order[:-1][~new[1:]], order[1:][~new[1:]]  # the two sides of an edge
    flip = v[a] != v[b]  # the two faces run along the edge in opposite directions
    a = np.r_[a, nxt[a]]
    b = np.r_[np.where(flip, nxt[b], b), np.where(flip, b, nxt[b])]
    at = rim[v[a]]
    ij = (num[a[at]], num[b[at]])
    A = sparse.coo_matrix((np.ones(len(ij[0]), np.int8), ij), shape=(len(cor),) * 2)
    _, fan = connected_components(A, directed=False)
    _, first = np.unique(fan, return_index=True)
    own = v[cor[first]]  # per fan, its vertex
    by = np.argsort(own, kind="stable")
    extra = by[1:][own[by][1:] == own[by][:-1]]  # all but a vertex's first fan
    name = own.copy()
    name[extra] = nv + np.arange(len(extra))
    out.reshape(-1)[cor] = name[fan]
    src = np.concatenate([src, own[extra]])
    return out, src


def write_vtk(
    path: str,
    aff: npt.ArrayLike,
    pts_vox: npt.ArrayLike,
    tri: npt.ArrayLike,
    arrays: dict[str, npt.ArrayLike],
) -> None:
    """Write a triangle mesh as a legacy ASCII VTK polydata file.

    pts_vox are voxel coordinates; aff is the volume's NIfTI affine (4 x 4).
    The points are written in NIfTI RAS world coordinates, which is what
    ITK-SNAP 4.4 lines up with the volume. arrays are point data (one value per
    point, NaN written as -1).
    """
    a = np.asarray(aff)
    p = np.asarray(pts_vox)
    # nibabel.affines.apply_affine
    ras = (p.reshape(-1, p.shape[-1]) @ a[:-1, :-1].T + a[:-1, -1][None, :]).reshape(
        p.shape
    )
    t = np.asarray(tri)
    with open(path, "w") as f:
        f.write(
            "# vtk DataFile Version 3.0\n"
            f"{os.path.basename(path)}\nASCII\nDATASET POLYDATA\n"
        )
        f.write(f"POINTS {len(ras)} float\n")
        np.savetxt(f, ras, fmt="%.4f")
        f.write(f"POLYGONS {len(t)} {4 * len(t)}\n")
        np.savetxt(f, np.c_[np.full(len(t), 3), t], fmt="%d")
        f.write(f"POINT_DATA {len(ras)}\n")
        for name, arr in arrays.items():
            f.write(f"SCALARS {name} float 1\nLOOKUP_TABLE default\n")
            np.savetxt(f, np.nan_to_num(np.asarray(arr), nan=-1), fmt="%.4f")
