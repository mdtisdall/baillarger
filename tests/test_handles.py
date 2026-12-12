"""Tests for baillarger.handles: the Kuhn topology against the marching
tetrahedra mesh and a global check, and handle removal on phantoms with known
answers (a drilled hole is filled, a thin bridge and a pinhole contact are
cut, cavities and islands are kept)."""

import hashlib

import numpy as np
import numpy.typing as npt
from scipy import ndimage as ndi

from baillarger import handles as H
from baillarger.mesh import _TETS, marching_tetrahedra, topology

type Bool3 = npt.NDArray[np.bool_]


def mesh_topology(obj: Bool3) -> dict[str, float]:
    v, f = marching_tetrahedra(obj.astype(np.float64), 0.5)
    return topology(f, len(v))


def ball(n: int, r: float, c: tuple[float, float, float] | None = None) -> Bool3:
    g = np.indices((n, n, n)).astype(float)
    c = c or (n // 2, n // 2, n // 2)
    out: Bool3 = ((g - np.array(c)[:, None, None, None]) ** 2).sum(0) <= r * r
    return out


def ring() -> Bool3:
    """A square ring, 5 voxels wide and 6 high, round a 14 x 14 hole."""
    a = np.zeros((30, 30, 12), bool)
    a[3:27, 3:27, 3:9] = True
    a[8:22, 8:22, :] = False
    return a


def blobs(seed: int, n: int = 18, sigma: float = 1.2) -> Bool3:
    rng = np.random.default_rng(seed)
    a = ndi.gaussian_filter(rng.random((n, n, n)), sigma) > 0.5
    a[:2], a[-2:], a[:, :2], a[:, -2:], a[:, :, :2], a[:, :, -2:] = (False,) * 6
    return a


def changes(a: Bool3, r: H.HandleRemoval) -> tuple[int, int]:
    """(voxels added, voxels removed)."""
    return int((r.obj & ~a).sum()), int((a & ~r.obj).sum())


# ---------------------------------------------------------------- Kuhn topology


def test_tetrahedra_and_link_match_the_mesher() -> None:
    assert np.array_equal(H._TETS, _TETS)
    assert H.KUHN_OFFSETS.shape == (14, 3)
    assert set(map(tuple, H.KUHN_OFFSETS)) == set(map(tuple, -H.KUHN_OFFSETS))
    edges = {
        tuple(sorted((int(t[a]), int(t[b]))))
        for t in H.LINK_TRIANGLES
        for a, b in ((0, 1), (1, 2), (2, 0))
    }
    # a triangulated sphere: V - E + F = 14 - 36 + 24 = 2
    assert (len(edges), len(H.LINK_TRIANGLES)) == (36, 24)
    assert [len(t) for t in H._SIMPLICES] == [1, 7, 12, 6]


def test_euler_matches_the_mesh() -> None:
    for seed in range(8):
        a = blobs(seed)
        # the boundary of a compact 3-manifold: chi(surface) = 2 chi(solid)
        assert mesh_topology(a)["chi"] == 2 * H.kuhn_euler(a)


def test_betti_of_known_solids() -> None:
    assert H.kuhn_betti(ball(15, 5)) == (1, 0, 0)
    assert H.kuhn_betti(ball(17, 7) & ~ball(17, 3)) == (1, 0, 1)
    assert H.kuhn_betti(ring()) == (1, 1, 0)
    two = ring()
    two[3:27, 14:16, 3:9] = True  # a crossbar: genus 2
    assert H.kuhn_betti(two) == (1, 2, 0)
    assert H.kuhn_betti(ball(21, 4, (5, 5, 5)) | ball(21, 4, (15, 15, 15))) == (2, 0, 0)


def link_contractible(m: int) -> bool:
    """Whether the full subcomplex of the link on the bits of m is contractible:
    a planar complex is, exactly when it is connected and chi = 1."""
    on = [k for k in range(14) if m >> k & 1]
    if not on:
        return False
    tris = [t for t in H.LINK_TRIANGLES if all(m >> int(k) & 1 for k in t)]
    edges = {
        tuple(sorted((int(t[a]), int(t[b]))))
        for t in H.LINK_TRIANGLES
        for a, b in ((0, 1), (1, 2), (2, 0))
        if m >> int(t[a]) & 1 and m >> int(t[b]) & 1
    }
    g = np.zeros((14, 14), bool)
    for a, b in edges:
        g[a, b] = g[b, a] = True
    seen, stack = {on[0]}, [on[0]]
    while stack:
        for j in np.flatnonzero(g[stack.pop()]).tolist():
            if j not in seen:
                seen.add(j)
                stack.append(j)
    return len(seen) == len(on) and len(on) - len(edges) + len(tris) == 1


def test_simple_table_matches_the_link_condition() -> None:
    # adding a vertex to a full subcomplex keeps its homotopy type exactly when
    # the vertex's link in the subcomplex is contractible
    for m in range(1 << 14):
        assert bool(H.SIMPLE[m]) == link_contractible(m), m


def test_simple_points_keep_the_betti_numbers() -> None:
    rng = np.random.default_rng(1)
    n_simple = 0
    for _ in range(400):
        a = np.zeros((5, 5, 5), bool)
        a[1:4, 1:4, 1:4] = rng.random((3, 3, 3)) < rng.uniform(0.2, 0.8)
        a[2, 2, 2] = False
        m = sum(1 << k for k, o in enumerate(H.KUHN_OFFSETS) if a[tuple(o + 2)])
        b = a.copy()
        b[2, 2, 2] = True
        if H.SIMPLE[m]:
            n_simple += 1
            assert H.kuhn_betti(a) == H.kuhn_betti(b)
    assert n_simple > 50


# ---------------------------------------------------------------- handle removal


def test_no_handle_no_change() -> None:
    for a in (ball(15, 5), ball(17, 7) & ~ball(17, 3)):
        r = H.remove_handles(a)
        assert np.array_equal(r.obj, a) and r.moves == []


def test_drilled_hole_is_filled() -> None:
    a = np.zeros((20, 20, 20), bool)
    a[4:16, 4:16, 4:16] = True
    a[9:11, 9:11, :] = False  # a 2 x 2 tunnel through a 12-voxel block
    assert H.kuhn_betti(a) == (1, 1, 0)
    r = H.remove_handles(a)
    assert H.kuhn_betti(r.obj) == (1, 0, 0)
    assert [m.kind for m in r.moves] == ["fill"]
    assert changes(a, r) == (4, 0)


def test_thin_bridge_is_cut() -> None:
    a = ring()
    a[3:8, 13:17, 3:9] = False
    a[5, 13:17, 6] = True  # the ring closed by a rod one voxel across
    assert H.kuhn_betti(a) == (1, 1, 0)
    r = H.remove_handles(a)
    assert H.kuhn_betti(r.obj) == (1, 0, 0)
    assert [m.kind for m in r.moves] == ["cut"]
    assert changes(a, r) == (0, 1)


def test_thick_ring_is_cut_not_filled() -> None:
    # cut: 5 x 6 = 30 voxels across the ring; fill: about 14 x 14 = 196
    a = ring()
    r = H.remove_handles(a)
    added, removed = changes(a, r)
    assert H.kuhn_betti(r.obj) == (1, 0, 0)
    assert [m.kind for m in r.moves] == ["cut"]
    assert added == 0 and removed <= 2 * 30


def test_pinhole_between_two_sheets_is_cut() -> None:
    # two sheets joined along one edge (a fold), touching at one column
    a = np.zeros((30, 30, 16), bool)
    a[3:27, 3:27, 3:6] = True
    a[3:27, 3:27, 9:12] = True
    a[3:6, 3:27, 3:12] = True
    a[18, 15, 6:9] = True
    assert H.kuhn_betti(a) == (1, 1, 0)
    r = H.remove_handles(a)
    assert H.kuhn_betti(r.obj) == (1, 0, 0)
    assert [m.kind for m in r.moves] == ["cut"]
    added, removed = changes(a, r)
    assert added == 0 and 1 <= removed <= 3
    assert all(a[tuple(p)] and p[2] in (6, 7, 8) for m in r.moves for p in m.voxels)


def test_cavities_and_islands_are_kept() -> None:
    n = 40
    a = ball(n, 9, (14, 14, 14)) & ~ball(n, 4, (14, 14, 14))  # a hollow ball
    a |= ball(n, 1.5, (14, 14, 14))  # an island in its cavity
    a |= ball(n, 2.5, (34, 6, 34))  # an island outside
    a[7:22, 22:37, 12:17] = True  # a thick square ring fused to the shell
    a[11:18, 26:33, :] = False
    assert H.kuhn_betti(a) == (3, 1, 1)
    r = H.remove_handles(a)
    assert H.kuhn_betti(r.obj) == (3, 0, 1)
    assert [m.kind for m in r.moves] == ["cut"]
    assert r.obj[14, 14, 14] and not r.obj[14, 14, 11]  # island and cavity kept


def test_random_blobs_become_handle_free_and_the_mesh_genus_zero() -> None:
    for seed in range(12):
        a = blobs(seed, 22)
        b0, b1, b2 = H.kuhn_betti(a)
        r = H.remove_handles(a)
        assert H.kuhn_betti(r.obj) == (b0, 0, b2), seed
        assert np.array_equal(result(a, r.moves), r.obj), seed
        t = mesh_topology(r.obj)
        assert t["genus"] == 0 and t["nonmanifold_edges"] == 0
        # any box crop of a handle-free solid gives planar pieces
        for lo in ((0, 0, 0), (5, 3, 7), (8, 8, 2)):
            crop = r.obj[lo[0] : lo[0] + 12, lo[1] : lo[1] + 13, lo[2] : lo[2] + 11]
            assert mesh_topology(crop)["genus"] == 0, (seed, lo)


def filled_cavities(a: Bool3) -> tuple[Bool3, Bool3]:
    """a with its cavities (background pieces, Kuhn adjacency, that do not
    reach outside the array) filled, and the cavities."""
    lab, _ = ndi.label(np.pad(~a, 1, constant_values=True), H.kuhn_structure())
    cav = ((lab != lab[0, 0, 0]) & (lab > 0))[1:-1, 1:-1, 1:-1]
    return a | cav, cav


def replay(a: Bool3, moves: list[H.Move]) -> list[Bool3]:
    """The object with a's cavities filled, before the moves and after each
    (cuts make background, fills make object, in order)."""
    x = filled_cavities(a)[0]
    out = [x.copy()]
    for m in moves:
        x[tuple(m.voxels.T)] = m.kind == "fill"
        out.append(x.copy())
    return out


def result(a: Bool3, moves: list[H.Move]) -> Bool3:
    """The output that the moves give: the last state of replay with a's
    cavities emptied again."""
    out: Bool3 = replay(a, moves)[-1] & ~filled_cavities(a)[1]
    return out


def test_each_move_removes_the_handles_it_carries() -> None:
    # finer blobs: walls of the two phases that touch and block each other.
    # A move that changes voxels but leaves the handle (a wall claimed voxel
    # by voxel by the other front, stopped short) cannot happen: each move
    # lowers b1 of the cavity-filled object by its handles, at least 1, the
    # moves sum to b1, and the object then has no handle. Each component on
    # its own (remove_handles treats them so)
    n_moves = 0
    for seed in range(40):
        lab, n = ndi.label(blobs(seed, 18, 1.0), H.kuhn_structure())
        for k in range(1, n + 1):
            a = lab == k
            r = H.remove_handles(a)
            states = replay(a, r.moves)
            assert H.kuhn_betti(states[-1]) == (1, 0, 0), seed
            assert np.array_equal(result(a, r.moves), r.obj), seed
            assert sum(m.handles for m in r.moves) == H.kuhn_betti(states[0])[1]
            for m, x0, x1 in zip(r.moves, states[:-1], states[1:], strict=True):
                assert m.handles >= 1 and len(m.voxels), seed
                d = H.kuhn_betti(x0)[1] - H.kuhn_betti(x1)[1]
                assert d == m.handles, (seed, k, m.kind, len(m.voxels))
            n_moves += len(r.moves)
    assert n_moves > 300


def holes_in_a_row() -> Bool3:
    """A slab 3 voxels thick with three 3 x 3 holes in a row, 1 voxel apart:
    each bar between two holes is a strand between two tunnels."""
    a = np.zeros((22, 14, 7), bool)
    a[2:-2, 2:-2, 2:5] = True
    for i in (4, 8, 12):
        a[i : i + 3, 5:8, :] = False
    return a


def test_a_strand_between_two_tunnels_is_cut_whole() -> None:
    # the fault of the method before: the background front took a bar
    # voxel by voxel and stopped short (two cuts of 2 voxels that removed no
    # handle), and other moves removed the handles. Now each move removes one
    a = holes_in_a_row()
    assert H.kuhn_betti(a) == (1, 3, 0)
    r = H.remove_handles(a)
    states = replay(a, r.moves)
    assert H.kuhn_betti(r.obj) == (1, 0, 0)
    assert [m.handles for m in r.moves] == [1, 1, 1]
    for x0, x1 in zip(states[:-1], states[1:], strict=True):
        assert H.kuhn_betti(x0)[1] - H.kuhn_betti(x1)[1] == 1


def test_a_voxel_can_change_twice() -> None:
    # a later move can change a voxel back (Move); the moves in order still
    # give the output, and a move can be undone whole by later ones
    lab, n = ndi.label(blobs(72, 12, 0.9), H.kuhn_structure())
    assert n == 1
    a = lab == 1
    r = H.remove_handles(a)
    seen: dict[tuple[int, ...], int] = {}
    for m in r.moves:
        for v in map(tuple, m.voxels.tolist()):
            seen[v] = seen.get(v, 0) + 1
    assert max(seen.values()) == 2
    assert np.array_equal(result(a, r.moves), r.obj)
    net = r.obj != a
    assert any(not net[tuple(m.voxels.T)].any() for m in r.moves)


def test_a_cut_next_to_a_cavity_can_open_it() -> None:
    # the caveat of the module docstring: the proof is for the object with
    # its cavities filled; emptying them can turn a cavity into a tunnel.
    # A square ring of a 5 x 5 bar with a void loop along its core: its
    # cut joins the void to the outside
    a = np.zeros((24, 24, 9), bool)
    a[2:22, 2:22, 2:7] = True
    a[7:17, 7:17, :] = False
    a[4:20, 4:20, 4] = False
    a[5:19, 5:19, 4] = True
    a[7:17, 7:17, 4] = False
    assert H.kuhn_betti(a) == (1, 2, 1)
    r = H.remove_handles(a)
    assert H.kuhn_betti(replay(a, r.moves)[-1]) == (1, 0, 0)
    assert H.kuhn_betti(r.obj) == (1, 1, 0)


def test_a_move_changes_its_whole_wall() -> None:
    # the ring closed by a rod 2 x 2 x 4: the cut takes the rod's whole
    # cross-section where the fronts met, never part of it
    a = ring()
    a[3:8, 13:17, 3:9] = False
    a[5:7, 13:17, 5:7] = True
    r = H.remove_handles(a)
    assert H.kuhn_betti(r.obj) == (1, 0, 0)
    assert [(m.kind, m.handles) for m in r.moves] == [("cut", 1)]
    assert changes(a, r) == (0, 4)


# ---------------------------------------------------------------- exact output


def perforated_slab(k: int, seed: int) -> Bool3:
    """A slab 8 voxels thick with k tunnels (radius 1.5 to 3) through it on a
    jittered grid 12 voxels apart: b1 = k."""
    rng = np.random.default_rng(seed)
    m = int(np.ceil(np.sqrt(k)))
    n = m * 12 + 8
    a = np.zeros((n, n, 24), bool)
    a[2:-2, 2:-2, 8:16] = True
    i, j = np.mgrid[:n, :n]
    for t in range(k):
        cx = 10 + (t // m) * 12 + int(rng.integers(-2, 3))
        cy = 10 + (t % m) * 12 + int(rng.integers(-2, 3))
        r = rng.uniform(1.5, 3.0)
        a[(i - cx) ** 2 + (j - cy) ** 2 <= r * r, :] = False
    return a


def digest(obj: Bool3, moves: list[H.Move]) -> str:
    """A hash of an output and its moves, in order."""
    h = hashlib.sha256(np.packbits(obj).tobytes() + str(obj.shape).encode())
    for m in moves:
        h.update(m.kind.encode() + np.ascontiguousarray(m.voxels, np.int64).tobytes())
        h.update(str(m.handles).encode())
    return h.hexdigest()[:16]


def reference_digests() -> dict[str, str]:
    """The digests of remove_handles (and _remove_one on a padded array) on
    the phantoms of the tests above and on perforated slabs."""
    hole = np.zeros((20, 20, 20), bool)
    hole[4:16, 4:16, 4:16] = True
    hole[9:11, 9:11, :] = False
    bridge = ring()
    bridge[3:8, 13:17, 3:9] = False
    bridge[5, 13:17, 6] = True
    sheets = np.zeros((30, 30, 16), bool)
    sheets[3:27, 3:27, 3:6] = True
    sheets[3:27, 3:27, 9:12] = True
    sheets[3:6, 3:27, 3:12] = True
    sheets[18, 15, 6:9] = True
    shell = ball(40, 9, (14, 14, 14)) & ~ball(40, 4, (14, 14, 14))
    shell |= ball(40, 1.5, (14, 14, 14)) | ball(40, 2.5, (34, 6, 34))
    shell[7:22, 22:37, 12:17] = True
    shell[11:18, 26:33, :] = False
    cases: dict[str, Bool3] = {
        "hole": hole,
        "bridge": bridge,
        "ring": ring(),
        "sheets": sheets,
        "shell": shell,
        "slab": perforated_slab(16, 16),
    }
    cases |= {f"blobs22-{s}": blobs(s, 22) for s in range(12)}
    cases |= {f"blobs18-{s}": blobs(s, 18, 1.0) for s in range(40)}
    out = {}
    for name, a in cases.items():
        r = H.remove_handles(a)
        out[name] = digest(r.obj, r.moves)
    # one component in a padded box, straight to _remove_one
    out["slab-padded"] = digest(*H._remove_one(np.pad(perforated_slab(16, 16), 20)))
    return out


REFERENCE = {
    "hole": "abb333dbd073f6b4",
    "bridge": "d3413b58c617b183",
    "ring": "0f43993a956832b0",
    "sheets": "f158bb277284aea7",
    "shell": "346d1b589648fb58",
    "slab": "9fe0485db540fc59",
    "blobs22-0": "8922ebe9c440afda",
    "blobs22-1": "0c97c4dc5adab1c4",
    "blobs22-2": "777d1434175a2c8b",
    "blobs22-3": "ae55cfa34c8a8f42",
    "blobs22-4": "ff143a5356926e14",
    "blobs22-5": "9d13a9ef135d26db",
    "blobs22-6": "653ba5bffc5a85c2",
    "blobs22-7": "270898a934bef2d5",
    "blobs22-8": "7599a2c606ce8a8d",
    "blobs22-9": "c3c47836aa1d06dd",
    "blobs22-10": "e3b42e9decef2437",
    "blobs22-11": "e6ab96832c070023",
    "blobs18-0": "883f4a631dbc4a3e",
    "blobs18-1": "67f1af2e79fab488",
    "blobs18-2": "cd17d1a503ba5b1a",
    "blobs18-3": "cedead5d675b97f6",
    "blobs18-4": "78d6d9327157f2ed",
    "blobs18-5": "da2f3afa6df34f75",
    "blobs18-6": "34e2d9916efaded6",
    "blobs18-7": "a14e20f2d521bd4f",
    "blobs18-8": "37789ef61b56570d",
    "blobs18-9": "60f07e7e768c624a",
    "blobs18-10": "e509de2ffddeb227",
    "blobs18-11": "84c81674ed68ff38",
    "blobs18-12": "1d96c9d875d6327b",
    "blobs18-13": "16a7a90791db77e8",
    "blobs18-14": "a8a5ae9fdd2838bd",
    "blobs18-15": "24347e230bd9a5b5",
    "blobs18-16": "7f60b17cf40765be",
    "blobs18-17": "4b5ea30f5f792eb4",
    "blobs18-18": "f09dd9756e9226b4",
    "blobs18-19": "2411c9851f519a93",
    "blobs18-20": "79960b34672b04e6",
    "blobs18-21": "6491299b1d24b6e7",
    "blobs18-22": "e56eb2507643167d",
    "blobs18-23": "6f771f13f26e31cf",
    "blobs18-24": "879c43cbdda11c21",
    "blobs18-25": "29faa65e1b79bb29",
    "blobs18-26": "a93095e90035add3",
    "blobs18-27": "a8a48308776b9828",
    "blobs18-28": "eb890286922b2557",
    "blobs18-29": "40297acd9496db3c",
    "blobs18-30": "4ac05c4c757bdc4b",
    "blobs18-31": "37471b4ef7f3fed6",
    "blobs18-32": "21b9fdf2a3af97e4",
    "blobs18-33": "555a8c37933df83d",
    "blobs18-34": "2aba4003f7d7a333",
    "blobs18-35": "1c6b7b9370cc08ce",
    "blobs18-36": "9af3d8ae7d6c15e1",
    "blobs18-37": "a8beac53144668f9",
    "blobs18-38": "15987a9a7641dcb3",
    "blobs18-39": "6a22dafd4c2c262e",
    "slab-padded": "31ca961f358b3c0f",
}


def test_output_is_the_reference_output() -> None:
    # exact output of the whole-wall moves: any change in the order of the
    # claims or the moves shows here
    assert H.kuhn_betti(perforated_slab(16, 16)) == (1, 16, 0)
    assert reference_digests() == REFERENCE


def thin_ring(tail: bool = False) -> Bool3:
    """A square ring of a bar 2 x 2 voxels round a 10 x 10 hole; with tail, a
    bar 12 voxels long that leaves the ring's corner."""
    a = np.zeros((40, 20, 8), bool)
    a[3:17, 3:17, 3:5] = True
    a[5:15, 5:15, :] = False
    if tail:
        a[17:35, 3:5, 3:5] = True
    return a


def cut_voxels(r: H.HandleRemoval) -> set[tuple[int, ...]]:
    return {tuple(v) for m in r.moves for v in m.voxels.tolist()}


def test_no_verified_voxel_gives_the_same_moves() -> None:
    a = thin_ring()
    r0 = H.remove_handles(a)
    r1 = H.remove_handles(a, np.zeros(a.shape, bool))
    assert digest(r0.obj, r0.moves) == digest(r1.obj, r1.moves)


def test_a_verified_wall_moves_the_fix_elsewhere() -> None:
    a = thin_ring()
    r0 = H.remove_handles(a)
    first = cut_voxels(r0)
    assert first and H.kuhn_betti(r0.obj) == (1, 0, 0)
    ver = np.zeros(a.shape, bool)
    ver[tuple(np.array(sorted(first)).T)] = True
    r1 = H.remove_handles(a, ver)
    assert H.kuhn_betti(r1.obj) == (1, 0, 0)
    assert not cut_voxels(r1) & first  # no verified voxel changes
    assert len(cut_voxels(r1)) == len(first)  # an equal wall elsewhere


def test_a_fix_goes_through_verified_voxels_if_it_must() -> None:
    a = thin_ring()
    r = H.remove_handles(a, np.ones(a.shape, bool))  # every voxel verified
    assert H.kuhn_betti(r.obj) == (1, 0, 0)
    assert cut_voxels(r) == cut_voxels(H.remove_handles(a))


def test_a_verified_voxel_far_from_the_handle_changes_no_move() -> None:
    a = thin_ring(tail=True)
    ver = np.zeros(a.shape, bool)
    ver[33, 3, 3] = True  # the end of the tail, far from the ring
    r0, r1 = H.remove_handles(a), H.remove_handles(a, ver)
    assert digest(r0.obj, r0.moves) == digest(r1.obj, r1.moves)
