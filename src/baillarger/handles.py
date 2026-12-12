"""Topology of a voxel object on the Kuhn tetrahedralization, and the
automatic removal of its handles.

baillarger.mesh.marching_tetrahedra contours the piecewise-linear
interpolant on the Kuhn tetrahedralization of the grid (every cube split into
6 tetrahedra round its main diagonal). For a binary field contoured at 0.5,
the region inside the surface deformation-retracts onto the full subcomplex
of that tetrahedralization spanned by the object voxels, and the region
outside onto the full subcomplex spanned by the background voxels. So the
topology of the mesh is the topology of the object with the Kuhn adjacency:
two voxels are neighbours when their offset is one of the 14 vectors with
entries in {0, 1} or in {0, -1} (the edges of the tetrahedra). This adjacency
is the same for object and background, so there is no (26, 6) or (6, 26)
choice to make, and the 6- and 26-connected answers of baillarger.topology
can disagree with the mesh.

Betti numbers. kuhn_euler counts the simplices of the full subcomplex
(vertices - edges + triangles - tetrahedra). kuhn_betti gives (b0, b1, b2):
components, handles and cavities, with b1 = b0 + b2 - chi. When b1 = 0, every
closed component of the boundary surface is a sphere (for a compact region of
space, the boundary's total genus equals b1), so every piece of that surface
cut out by a box is planar: genus 0.

Simple points. A voxel is simple when adding it to the object (or removing
it) changes no Betti number of the object or of the background. Its link (the
14 neighbours, triangulated as a 2-sphere by the 24 triangles opposite the
voxel in its tetrahedra) decides: the voxel is simple exactly when the object
neighbours form one connected piece of the link and the background
neighbours form one connected piece. A table of the 2^14 cases gives the test.

remove_handles makes b1 = 0 and keeps b0 and b2 for an object without
cavities (the caveat below). It treats each object
component on its own, with the other components as background (one
background front could not separate two components without changing its own
topology), and returns the union. For one component it grows two regions,
each only by simple points, so each keeps its topology:

1. The component's cavities (background components that do not reach the
   array border) are filled first and emptied again at the end, and every
   other background voxel belongs to one region, the background front, grown
   from the border. The object front is grown from the deepest voxel of the
   component. Object voxels are claimed by the object front, background
   voxels by the background front, deepest first (squared distance to the
   other phase, in voxel units: the voxels are taken as cubes). A front can
   never close a loop, so round each handle the object front meets itself at
   a wall across the handle's bridge, near its thinnest place, and the background
   front meets itself at a wall across its tunnel. The walls stay unclaimed.
2. The unclaimed voxels are split into walls (connected pieces of one phase).
   Each wall W of front F carries h(W) handles (below). Every wall with
   h = 0 joins its own front whole, which changes no voxel. Otherwise the
   first wall in order (fewest verified voxels, then fewest voxels, then the
   cut, then the lowest voxel index) changes phase whole: an object wall
   becomes background (a cut), a background wall becomes object (a fill).
   This removes exactly h(W) handles. Its voxels are then unclaimed voxels of
   their new phase, and both fronts grow again by simple points. Repeat until
   no voxel is unclaimed.

So each handle is resolved by a cut or a fill of a whole wall where the
fronts met, the smaller one first. The result is the object front with the
cavities emptied again. The union of the components keeps b1 = 0 unless a
fill of one component touches another (not checked here;
baillarger.white_dseg.wm_topo checks it).

Caveat: cavities. The proof below is for the object with its cavities
filled. Emptying them again at the end is not covered: a cut that holds a
cavity voxel or runs next to a cavity can join the cavity to the outside,
which turns it into a tunnel (b1 > 0, b2 lower). The method before had the
same limit. baillarger.white_dseg.wm_topo fills the mask's cavities before it
calls remove_handles and refuses a result with b1 or b2 above 0, so the
pipeline does not meet this case.

Why it is exact. Write K(S) for the full subcomplex on the voxels S, and the
object phase P for the object front and the unclaimed object voxels (the
object as it now is). Invariants: each front has the homology it started with
(the object front (1, 0, 0), the background front, with the border, (1, 0,
1)); each phase is connected and the background phase reaches the border.

- Two walls of one phase never touch (they would be one wall), so the
  neighbours of a wall are in its own front or in the other phase. A wall
  with all its neighbours in its own front would be a new cavity of that
  front. So every wall touches the other phase, and, its phase being
  connected, its own front: a phase change keeps both phases connected.
- h(W) = chi(N) - chi(N + W), with N the voxels of F next to W. A simplex of
  K(F + W) with a vertex in W has all its vertices in W + N, so K(F + W) is
  the union of K(F) and K(W + N), which meet in K(N), and chi is additive:
  chi(F + W) = chi(F) - h(W). F + W is connected. It has no new cavity: the
  other phase is connected and holds the other front, so a new cavity would
  hold only walls of F's phase; these do not touch W, so it would be a
  cavity of F. So h(W) = b1(F + W) - b1(F) = b1(F + W) >= 0, the handles
  that W adds to F, and it needs only a box round W.
- The walls of one phase do not touch, so the same additivity over all of
  them gives chi(P) = chi(F) - sum of h over the object walls. P is
  connected and, as the complement of a connected background phase that
  reaches the border, has no cavity; so b0 and b2 of P are those of F, and
  b1(P) is the sum of h. The background phase likewise (its b2 is 1, that of
  its front: the border round the object). b1 of the two phases is the same
  (Alexander duality).
- A wall with h = 0 joined whole keeps the front's homology. A wall that
  changes phase takes its h(W) handles out of the sum of its phase and leaves
  the other walls' h alone, so b1(P) falls by h(W) >= 1. Growth by simple
  points changes no phase and keeps both fronts' homology.
- So the loop ends after at most b1 phase changes, each pass claims voxels or
  removes a handle, and when b1(P) = 0 every wall has h = 0 and joins its
  front. Nothing is left unclaimed, and the result, before the cavities are
  emptied, is the object front: (1, 0, 0).

A wall claimed voxel by voxel by the other front (the method before) can stop
short where no single voxel is simple for it; the handle then stays, the
voxels taken are changed for nothing, and a later fill removes the handle from
the other side. Moving whole walls cannot do that.
"""

import hashlib
import itertools
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from baillarger._jit import njit

type Bool = npt.NDArray[np.bool_]
type Int = npt.NDArray[np.int64]

_U, _OBJ, _BG = 0, 1, 2  # voxel states: unclaimed, object front, background front
_IDX_BITS = 30  # flat index bits in a heap key
_PRIO_BITS = 32  # depth bits in a heap key, above the index
# heap key, high to low: 1 if not verified | depth (dmax - d2) | flat index;
# phase 1.6's P order can take the depth's place, below the verified bit
_VER_SHIFT = _IDX_BITS + _PRIO_BITS


def _kuhn_tets() -> npt.NDArray[np.int_]:
    """Corner offsets of the 6 tetrahedra of the unit cube, (6, 4, 3): (0,0,0),
    +e_a, +e_a+e_b, (1,1,1) for each order of the axes (the split of
    baillarger.mesh)."""
    tets = []
    for perm in itertools.permutations(range(3)):
        c = [np.zeros(3, int)]
        for ax in perm:
            nxt = c[-1].copy()
            nxt[ax] = 1
            c.append(nxt)
        tets.append(np.array(c))
    return np.array(tets)


_TETS = _kuhn_tets()


def _link() -> tuple[npt.NDArray[np.int_], npt.NDArray[np.int_]]:
    """The 14 neighbour offsets (14, 3) and the 24 triangles of the link of a
    vertex (24, 3), as indices into the offsets."""
    tris = []
    for tet in _TETS:
        for i in range(4):
            t = tet - tet[i]  # the tetrahedron moved so that corner i is at 0
            tris.append([tuple(p) for k, p in enumerate(t) if k != i])
    off = sorted({p for t in tris for p in t})
    pos = {p: k for k, p in enumerate(off)}
    return np.array(off), np.array([[pos[p] for p in t] for t in tris])


KUHN_OFFSETS, LINK_TRIANGLES = _link()


def kuhn_structure() -> Bool:
    """The 3x3x3 structuring element of the Kuhn adjacency (centre included),
    for scipy.ndimage.label."""
    s = np.zeros((3, 3, 3), bool)
    s[1, 1, 1] = True
    for o in KUHN_OFFSETS:
        s[tuple(o + 1)] = True
    return s


def _simple_table() -> Bool:
    edges = {
        tuple(sorted((int(t[a]), int(t[b]))))
        for t in LINK_TRIANGLES
        for a, b in ((0, 1), (1, 2), (2, 0))
    }
    adj = np.zeros(14, np.int64)
    for a, b in edges:
        adj[a] |= 1 << b
        adj[b] |= 1 << a

    def pieces(m: int) -> int:
        n, left = 0, m
        while left:
            n += 1
            stack = left & -left
            left &= ~stack
            while stack:
                b = (stack & -stack).bit_length() - 1
                stack &= ~(1 << b)
                nb = int(adj[b]) & left
                left &= ~nb
                stack |= nb
        return n

    full = (1 << 14) - 1
    return np.array([pieces(m) == 1 and pieces(full & ~m) == 1 for m in range(1 << 14)])


SIMPLE = _simple_table()
"""SIMPLE[m]: whether a voxel is simple when its object neighbours are the
bits of m (bit k: KUHN_OFFSETS[k])."""


def _simplex_types() -> list[list[npt.NDArray[np.int_]]]:
    """For each dimension 0..3, the simplices of the Kuhn tetrahedralization up
    to translation, each as its vertex offsets (all entries 0 or 1)."""
    out: list[set[tuple[tuple[int, ...], ...]]] = [set() for _ in range(4)]
    for tet in _TETS:
        for k in range(1, 5):
            for sub in itertools.combinations(range(4), k):
                p = sorted(tuple(int(c) for c in tet[i]) for i in sub)
                base = np.array(p[0])
                out[k - 1].add(
                    tuple(tuple(int(c) for c in np.array(q) - base) for q in p)
                )
    return [[np.array(s) for s in sorted(d)] for d in out]


_SIMPLICES = _simplex_types()


def kuhn_euler(obj: npt.ArrayLike) -> int:
    """Euler characteristic of the full subcomplex of the Kuhn
    tetrahedralization spanned by the object voxels (3D bool)."""
    a = np.pad(np.asarray(obj, bool), (0, 1))
    n = np.array(a.shape) - 1
    chi = 0
    for dim, types in enumerate(_SIMPLICES):
        for t in types:
            m = np.ones(tuple(n), bool)
            for o in t:
                m &= a[o[0] : o[0] + n[0], o[1] : o[1] + n[1], o[2] : o[2] + n[2]]
            chi += (-1) ** dim * int(m.sum())
    return chi


def kuhn_betti(obj: npt.ArrayLike) -> tuple[int, int, int]:
    """(b0, b1, b2) of the object (3D bool) with the Kuhn adjacency:
    components, handles, cavities. Outside the array is background."""
    a = np.pad(np.asarray(obj, bool), 1)
    s = kuhn_structure()
    b0 = int(ndi.label(a, s)[1])
    b2 = int(ndi.label(~a, s)[1]) - 1
    return b0, b0 + b2 - kuhn_euler(a), b2


# ---------------------------------------------------------------- growth


@njit
def _push(heap: Int, size: int, key: int) -> tuple[Int, int]:
    if size == heap.size:
        bigger = np.empty(2 * heap.size, np.int64)
        bigger[:size] = heap[:size]
        heap = bigger
    i = size
    heap[i] = key
    while i > 0:
        j = (i - 1) // 2
        if heap[j] <= heap[i]:
            break
        heap[i], heap[j] = heap[j], heap[i]
        i = j
    return heap, size + 1


@njit
def _pop(heap: Int, size: int) -> tuple[int, int]:
    top = heap[0]
    size -= 1
    heap[0] = heap[size]
    i = 0
    while True:
        a = 2 * i + 1
        b = a + 1
        s = i
        if a < size and heap[a] < heap[s]:
            s = a
        if b < size and heap[b] < heap[s]:
            s = b
        if s == i:
            break
        heap[i], heap[s] = heap[s], heap[i]
        i = s
    return top, size


@njit
def _link_mask(state: npt.NDArray[np.uint8], i: int, front: int, offs: Int) -> int:
    m = 0
    for k in range(14):
        if state[i + offs[k]] == front:
            m |= 1 << k
    return m


@njit
def _grow(
    state: npt.NDArray[np.uint8],
    phase: npt.NDArray[np.uint8],
    d2: npt.NDArray[np.int32],
    cand: Int,
    offs: Int,
    simple: Bool,
    dmax: int,
    queued: Bool,
    ver: Bool,
) -> int:
    """Each unclaimed voxel joins the front of its own phase (phase[i]: _OBJ or
    _BG), verified voxels (ver[i]) first, then deepest first, when it is
    simple for that front. cand: the voxels to start from (those next to
    their front are queued). queued: all False, the size of state; all False
    again on return (every voxel queued is popped). Returns the number of
    voxels claimed."""
    heap = np.empty(1024, np.int64)
    size = 0
    for i in cand:
        if state[i] != _U or queued[i]:
            continue
        for k in range(14):
            if state[i + offs[k]] == phase[i]:
                key = (int(not ver[i]) << _VER_SHIFT) | ((dmax - d2[i]) << _IDX_BITS)
                heap, size = _push(heap, size, key | i)
                queued[i] = True
                break
    n = 0
    mask = (1 << _IDX_BITS) - 1
    while size > 0:
        key, size = _pop(heap, size)
        i = key & mask
        queued[i] = False
        if state[i] != _U:
            continue
        f = phase[i]
        if not simple[_link_mask(state, i, f, offs)]:
            continue  # tested again when a neighbour joins f
        state[i] = f
        n += 1
        for k in range(14):
            j = i + offs[k]
            if state[j] == _U and phase[j] == f and not queued[j]:
                key = (int(not ver[j]) << _VER_SHIFT) | ((dmax - d2[j]) << _IDX_BITS)
                heap, size = _push(heap, size, key | j)
                queued[j] = True
    return n


@dataclass(frozen=True)
class Move:
    """One change: kind 'cut' (an object wall becomes background) or 'fill' (a
    background wall becomes object), its voxels (n, 3), in the coordinates of
    the input array, and the handles that it removed. A later move can change
    a voxel back."""

    kind: str
    voxels: npt.NDArray[np.intp]
    handles: int


@dataclass(frozen=True)
class HandleRemoval:
    """The result of remove_handles."""

    obj: Bool
    moves: list[Move]


def _walls(
    u: Int,
    phase: npt.NDArray[np.uint8],
    offs: Int,
    ver: Bool | None = None,
) -> list[Int]:
    """Connected pieces (Kuhn adjacency, one phase) of the voxels u (sorted
    flat indices: the unclaimed voxels), fewest verified voxels (ver, flat)
    first, then smallest; ties: object walls first, then lowest index."""
    if not u.size:
        return []
    ph = phase[u]
    rows, cols = [], []
    for o in offs:
        j = np.searchsorted(u, u + o)
        j = np.minimum(j, u.size - 1)
        hit = (u[j] == u + o) & (ph[j] == ph)
        rows.append(np.flatnonzero(hit))
        cols.append(j[hit])
    r, c = np.concatenate(rows), np.concatenate(cols)
    G = sparse.coo_matrix((np.ones(r.size), (r, c)), shape=(u.size, u.size))
    _, lab = connected_components(G, directed=False)
    order = np.argsort(lab, kind="stable")
    cuts = np.flatnonzero(np.diff(lab[order])) + 1
    walls = np.split(u[order], cuts)
    return sorted(
        walls,
        key=lambda w: (
            0 if ver is None else int(ver[w].sum()),
            w.size,
            int(phase[w[0]] != _OBJ),
            int(w[0]),
        ),
    )


def _wall_handles(state: npt.NDArray[np.uint8], front: int, w: Int) -> int:
    """h(W) of the module docstring: the handles that the voxels w (flat
    indices into the 3-D state, a wall of front's phase) add to front if it
    takes them whole, chi(N) - chi(N + w), N the front voxels next to w."""
    q = np.stack(np.unravel_index(w, state.shape), 1)
    lo, hi = q.min(0) - 2, q.max(0) + 3
    sub = state[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
    pm = np.zeros(sub.shape, bool)
    pm[tuple((q - lo).T)] = True
    n = ndi.binary_dilation(pm, kuhn_structure()) & (sub == front) & ~pm
    return kuhn_euler(n) - kuhn_euler(n | pm)


def _remove_one(obj: Bool, verified: Bool | None = None) -> tuple[Bool, list[Move]]:
    """remove_handles for an object with one component."""
    x = np.pad(obj, 2)
    ver = np.zeros(x.size, bool) if verified is None else np.pad(verified, 2).ravel()
    if x.size >= 1 << _IDX_BITS:
        raise ValueError("array too large for the heap keys")
    s = kuhn_structure()
    bg_lab, _ = ndi.label(~x, s)
    cavity = (bg_lab != bg_lab[0, 0, 0]) & (bg_lab > 0)
    del bg_lab
    xf = x | cavity
    d2a = np.where(
        xf,
        ndi.distance_transform_edt(xf) ** 2,
        ndi.distance_transform_edt(~xf) ** 2,
    )
    d2 = np.rint(d2a).astype(np.int32)
    del d2a
    dmax = int(d2.max()) + 1
    if dmax >= 1 << _PRIO_BITS:
        raise ValueError("depths too large for the heap keys")
    phase = np.where(xf, _OBJ, _BG).astype(np.uint8)
    state = np.zeros(x.shape, np.uint8)
    state[:2], state[-2:], state[:, :2], state[:, -2:] = _BG, _BG, _BG, _BG
    state[:, :, :2], state[:, :, -2:] = _BG, _BG
    state.flat[int(np.argmax(np.where(xf, d2, -1)))] = _OBJ

    offs = (
        KUHN_OFFSETS[:, 0] * x.shape[1] * x.shape[2]
        + KUHN_OFFSETS[:, 1] * x.shape[2]
        + KUHN_OFFSETS[:, 2]
    ).astype(np.int64)
    st, ph, dd = state.ravel(), phase.ravel(), d2.ravel()
    queued = np.zeros(st.size, np.bool_)
    _grow(st, ph, dd, np.flatnonzero(st == _U), offs, SIMPLE, dmax, queued, ver)

    # u: the unclaimed voxels, sorted. Voxels are only ever claimed, so each
    # pass refreshes u from its last value instead of from the whole array.
    # h(W) depends only on W, its phase and the state of its neighbours, so it
    # is kept for a wall that comes back unchanged.
    u = np.flatnonzero(st == _U)
    known: dict[bytes, int] = {}
    moves: list[Move] = []
    while u.size:
        walls = _walls(u, ph, offs, ver=ver)
        hs = []
        for w in walls:
            nb = (w[:, None] + offs[None, :]).ravel()
            key = hashlib.blake2b(
                w.tobytes() + ph[w[:1]].tobytes() + st[nb].tobytes(), digest_size=16
            ).digest()
            if key not in known:
                known[key] = _wall_handles(state, int(ph[w[0]]), w)
            if known[key] < 0:
                raise AssertionError("a wall with fewer than 0 handles")
            hs.append(known[key])
        free = [w for w, h in zip(walls, hs, strict=True) if h == 0]
        for w in free:
            st[w] = ph[w[0]]
        if not free:
            w, h = walls[0], hs[0]
            own = int(ph[w[0]])
            other = _BG if own == _OBJ else _OBJ
            if not (ph[(w[:, None] + offs[None, :]).ravel()] == other).any():
                raise AssertionError("a wall that does not touch the other phase")
            ph[w] = other
            vox = np.stack(np.unravel_index(w, x.shape), 1) - 2
            moves.append(Move("cut" if own == _OBJ else "fill", vox, h))
        u = u[st[u] == _U]
        _grow(st, ph, dd, u, offs, SIMPLE, dmax, queued, ver)
        u = u[st[u] == _U]

    out = (state == _OBJ) & ~cavity
    return out[2:-2, 2:-2, 2:-2], moves


def remove_handles(
    obj: npt.ArrayLike, verified: npt.ArrayLike | None = None
) -> HandleRemoval:
    """Remove every handle of the object (3D bool) with the Kuhn adjacency,
    keeping its components and cavities: each handle is cut or filled, a whole
    wall where the fronts met, the smaller first (module docstring). Outside
    the array is background. verified (3D bool, the shape of obj): the voxels that an
    answer set. They change last: they join their own front before other
    voxels, and a wall with fewer of them changes phase first. With None, no
    voxel is verified."""
    a = np.asarray(obj, bool)
    v = np.zeros(a.shape, bool) if verified is None else np.asarray(verified, bool)
    if v.shape != a.shape:
        raise ValueError(f"verified has shape {v.shape}, obj {a.shape}")
    lab, n = ndi.label(a, kuhn_structure())
    out = np.zeros_like(a)
    moves: list[Move] = []
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None:
            continue
        lo = np.array([max(t.start - 2, 0) for t in sl])
        hi = np.array([min(t.stop + 2, m) for t, m in zip(sl, a.shape, strict=True)])
        box = tuple(slice(int(p), int(q)) for p, q in zip(lo, hi, strict=True))
        got, mv = _remove_one(lab[box] == k, v[box])
        out[box] |= got
        moves += [Move(m.kind, m.voxels + lo, m.handles) for m in mv]
    return HandleRemoval(out, moves)
