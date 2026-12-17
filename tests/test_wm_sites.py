"""Tests for baillarger.wm_sites: misfacing faces, grouping, the per-site
measures, the queue order, and the files through the sites command (wm_sites.main)."""

from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import numpy.typing as npt
import pytest

from baillarger import white_dseg, white_surf
from baillarger import wm_sites as WS
from baillarger.mesh import edge_key
from baillarger.mesh_checks import FOLD_COS

# One xdist worker for the whole module: its module-scoped fixtures cost more
# to build than its tests take, so a worker that gets one of its tests would
# build them again (scripts/check: --dist loadgroup).
pytestmark = pytest.mark.xdist_group("test_wm_sites")

type Float = npt.NDArray[np.float64]
type Int = npt.NDArray[np.int64]


def sheet(n: int = 12) -> tuple[Float, Int]:
    """A flat grid of n x n vertices (spacing 1) at z = 5, faces facing +z."""
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    v = np.c_[i.ravel() + 2.0, j.ravel() + 2.0, np.full(n * n, 5.0)]
    F = []
    for a in range(n - 1):
        for b in range(n - 1):
            p, q, r, s = a * n + b, (a + 1) * n + b, (a + 1) * n + b + 1, a * n + b + 1
            F += [(p, q, r), (p, r, s)]
    return v, np.array(F, np.int64)


def fold(v: Float, f: Int, at: tuple[int, int], n: int = 12) -> list[int]:
    """Push the vertex at grid (a, b) past its neighbour at (a + 1, b + 1), so
    the faces between them turn over. Returns the faces that turned over."""
    k, o = at[0] * n + at[1], (at[0] + 1) * n + at[1] + 1
    before = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])[:, 2]
    v[k] = v[o] + [0.6, 0.6, 0.0]
    after = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])[:, 2]
    return np.flatnonzero((before > 0) & (after < 0)).tolist()


def test_misfacing_finds_exactly_the_turned_over_faces() -> None:
    v, f = sheet()
    assert not WS.misfacing(v, f).any()
    turned = fold(v, f, (4, 4))
    assert turned
    got = np.flatnonzero(WS.misfacing(v, f)).tolist()
    assert set(got) <= set(turned) | {
        i for i in range(len(f)) if set(f[i]) & set(np.unique(f[turned]))
    }
    assert set(turned) & set(got)


def test_grouping_links_points_within_the_radius() -> None:
    p = np.array([[0, 0, 0], [2.9, 0, 0], [5.8, 0, 0], [20, 0, 0], [20, 3.0, 0]], float)
    lab = WS.group(p, 3.0)
    assert lab[0] == lab[1] == lab[2] != lab[3]
    assert lab[3] == lab[4]  # exactly at the radius: linked
    assert len(WS.group(np.zeros((0, 3)))) == 0


def test_tissue_names() -> None:
    assert WS.tissue([42, 42, 3]) == "grey matter"
    assert WS.tissue([0, 24]) == "fluid"
    # the ventricles and the choroid plexus are outside the mask: fluid
    for lab in (4, 5, 31, 43, 44, 63):
        assert WS.tissue([lab]) == "fluid"
    assert WS.tissue([42, 43]) == "mixed"
    assert WS.tissue([53]) == "other"
    assert WS.tissue([42, 0]) == "mixed"
    assert WS.tissue([17, 53]) == "other"


def test_measures_on_built_volumes() -> None:
    shape = (31, 31, 31)
    c = np.array([15, 15, 15])
    # a strand one voxel wide in cortex
    seg = np.full(shape, 42, np.int16)
    seg[15, 15, 5:26] = 41
    mask = seg == 41
    m = WS.measure(seg, mask, np.zeros(shape, np.uint8), c)
    assert m["tissue"] == "grey matter" and m["wm_thickness"] == 1.0
    assert (m["wm_face_pieces"], m["wm_any_pieces"]) == (1, 1)
    # two strands touching only along an edge
    seg[16, 16, 5:26] = 41
    seg[15, 15, 5:26] = 42
    seg[15, 15, 5:15] = 41
    seg[16, 16, 16:26] = 42
    mask = seg == 41
    m = WS.measure(seg, mask, np.zeros(shape, np.uint8), c)
    assert m["wm_face_pieces"] > m["wm_any_pieces"]
    # a gap one voxel wide between two WM slabs, in fluid
    seg = np.full(shape, 41, np.int16)
    seg[15, :, :] = 0
    mask = seg == 41
    m = WS.measure(seg, mask, np.zeros(shape, np.uint8), c)
    assert m["tissue"] == "fluid" and m["gap_width"] == 1.0
    # fixes: counted by kind within FIX voxels (a cube), not beyond
    fx = np.zeros(shape, np.uint8)
    fx[15 + WS.FIX, 15, 15] = 1
    fx[15, 15 - WS.FIX, 15] = 2
    fx[15, 15, 15 + WS.FIX + 1] = 3
    m = WS.measure(seg, mask, fx, c)
    assert (m["cut"], m["fill"], m["cavity"]) == (1, 1, 0)


def test_find_sites_groups_folds_and_orders_the_queue() -> None:
    """Two folds far apart on a sheet, one in grey matter and one in fluid:
    two sites, the grey-matter one first, each at its fold."""
    v, f = sheet(16)
    t1 = fold(v, f, (3, 3), 16)
    t2 = fold(v, f, (11, 11), 16)
    shape = (24, 24, 12)
    seg = np.zeros(shape, np.int16)
    seg[:, :, :5] = 41  # WM below the sheet
    seg[:11, :11, 5:] = 42  # cortex above, round the first fold only
    keys = np.zeros(len(v), np.int64)
    S = WS.find_sites(v, f, v * 0.16, keys, seg, (41,), np.zeros(shape, np.uint8))
    # a fold in the plane has opposed normals: its creases join its site
    assert S.crease_edges > 0 and S.crease_rows == []
    assert sum(r["creases"] for r in S.rows) == S.crease_edges
    assert S.misfacing_faces >= len(t1) + len(t2) - 2
    assert len(S.rows) == 2
    first, second = S.rows
    assert first["rank"] == 1 and first["tissue"] == "grey matter"
    assert second["tissue"] == "fluid"
    for row, at in ((first, (3, 3)), (second, (11, 11))):
        assert abs(row["i"] - (at[0] + 2.5)) <= 2 and abs(row["j"] - (at[1] + 2.5)) <= 2


@pytest.fixture(scope="module")
def surf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A white surface through the dseg and surface commands."""
    d = tmp_path_factory.mktemp("sites")
    x = np.indices((34, 34, 30)).astype(float)
    r = np.sqrt(((x - np.array([16.6, 16.3, 14.8])[:, None, None, None]) ** 2).sum(0))
    a = np.zeros(x.shape[1:], np.int16)
    a[r < 13] = 42
    a[r < 9] = 41
    src = d / "in" / "sub-T01_ses-S1_aseg.nii.gz"
    src.parent.mkdir(parents=True)
    nib.save(nib.nifti1.Nifti1Image(a, np.diag([0.16, 0.16, 0.16, 1.0])), src)
    white_dseg.main([str(src), "--out", str(d / "deriv")])
    anat = d / "deriv/sub-T01/ses-S1/anat"
    dseg = anat / "sub-T01_ses-S1_desc-wmtopo_dseg.nii.gz"
    args = ["--block-cells", "8"]
    white_surf.main([str(dseg), "--out", str(d / "deriv"), *args])
    return anat / "sub-T01_ses-S1_hemi-R_white.surf.gii"


def test_the_sites_command_writes_and_reads_the_files(surf: Path) -> None:
    WS.main([str(surf)])
    p = WS.sites_paths(surf)
    rows, side = WS.read_sites(p["table"])
    assert side["Sites"] == len(rows) and side["Hemisphere"] == "R"
    assert side["MisfacingFaces"] >= len(rows)
    dseg = surf.with_name("sub-T01_ses-S1_desc-wmtopo_dseg.nii.gz")
    assert any(Path(s).name == dseg.name for s in side["Sources"])
    assert [r["rank"] for r in rows] == list(range(1, len(rows) + 1))
    assert {r["kind"] for r in rows} <= {"misfacing", "crease"}
    assert side["CreaseCosine"] == FOLD_COS and side["CreaseEdges"] >= 0
    for r in rows:
        # no crease: n/a in the file, None in the row
        none = r["proposal"] is None
        assert (r["creases"] == 0) == none == (r["crease_angle"] is None)
    # a table with another header is refused
    bad = p["table"].with_name("bad_desc-wmsites_sites.tsv")
    bad.write_text("rank\ti\n")
    bad.with_suffix(".json").write_text(p["sidecar"].read_text())
    with pytest.raises(ValueError, match="columns"):
        WS.read_sites(bad)


def test_the_sites_command_writes_to_another_directory(
    surf: Path, tmp_path: Path
) -> None:
    out = tmp_path / "elsewhere"
    WS.main([str(surf), "--out", str(out)])
    p = WS.sites_paths(surf, out)
    assert p["table"].parent == out and p["sidecar"].exists()
    rows, _ = WS.read_sites(p["table"])
    assert {r["kind"] for r in rows} <= {"misfacing", "crease"}


def test_random_sites_repeat_with_the_seed_and_differ_with_another() -> None:
    v, _ = sheet(16)
    shape = (24, 24, 12)
    seg = np.zeros(shape, np.int16)
    seg[:, :, :5] = 41
    fx = np.zeros(shape, np.uint8)
    a = WS.random_sites(v, 10, 7, seg, (41,), fx)
    assert a == WS.random_sites(v, 10, 7, seg, (41,), fx)
    b = WS.random_sites(v, 10, 8, seg, (41,), fx)
    assert [(r["i"], r["j"]) for r in a] != [(r["i"], r["j"]) for r in b]
    assert WS.random_sites(v, 0, 7, seg, (41,), fx) == []
    with pytest.raises(ValueError, match="vertices"):
        WS.random_sites(v, len(v) + 1, 7, seg, (41,), fx)


def test_random_sites_are_rounded_surface_vertices_and_unranked() -> None:
    v, _ = sheet(16)
    v = v + 0.3  # not on voxel centres, so rounding shows
    shape = (24, 24, 12)
    seg = np.zeros(shape, np.int16)
    seg[:, :, :5] = 41
    rows = WS.random_sites(v, 20, 3, seg, (41,), np.zeros(shape, np.uint8))
    assert len(rows) == 20
    voxels = {tuple(np.rint(p).astype(int)) for p in v}
    got = [(r["i"], r["j"], r["k"]) for r in rows]
    assert set(got) <= voxels
    assert all(
        r["kind"] == "random" and r["rank"] == 0 and r["faces"] == 0 for r in rows
    )
    assert set(rows[0]) == set(WS.COLUMNS)


def test_random_sites_clip_into_the_grid() -> None:
    v = np.array([[-0.4, 3.0, 99.0]])
    seg = np.zeros((5, 5, 5), np.int16)
    (row,) = WS.random_sites(v, 1, 0, seg, (41,), np.zeros((5, 5, 5), np.uint8))
    assert (row["i"], row["j"], row["k"]) == (0, 3, 4)


def test_random_count() -> None:
    assert WS.random_count(44, 0) == 0
    assert WS.random_count(44, 0.2) == 11  # 11 of 55
    for share in (-0.1, 1, 1.5):
        with pytest.raises(ValueError, match="random share"):
            WS.random_count(44, share)


def test_the_random_sites_are_among_the_ranked_ones() -> None:
    def at(*i: int) -> list[dict[str, Any]]:
        return [dict(i=x, j=0, k=0) for x in i]

    ranked = at(*range(8))
    rows = WS.mix(ranked, at(20, 3, 21, 20, 22), 5)  # 3 and the second 20: taken
    x = [r["i"] for r in rows]
    assert [a for a in x if a < 20] == list(range(8))
    assert [a for a in x if a >= 20] == [20, 21, 22]
    assert rows == WS.mix(ranked, at(20, 3, 21, 20, 22), 5)
    orders = [[r["i"] for r in WS.mix(ranked, at(20, 21), s)] for s in range(5)]
    assert len({tuple(a) for a in orders}) > 1
    assert WS.mix(ranked, [], 5) == ranked


def test_the_sites_command_puts_random_sites_in_the_file(
    surf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain, side = WS.read_sites(WS.write_sites(surf, tmp_path / "a")["table"])
    assert "RandomShare" not in side and side["SitesByKind"]["random"] == 0
    # the sphere has no ranked sites, so no share of them is random: ask for 3
    count = WS.random_count

    def three(n: int, share: float) -> int:
        count(n, share)  # still checks the share
        return 3 if share else 0

    monkeypatch.setattr(WS, "random_count", three)
    for d in ("b", "c"):
        WS.main(
            [str(surf), "--out", str(tmp_path / d)]
            + ["--random-share", "0.5", "--random-seed", "4"]
        )
    table = WS.sites_paths(surf, tmp_path / "b")["table"]
    rows, side = WS.read_sites(table)
    assert table.read_text() == (tmp_path / "c" / table.name).read_text()
    assert [r for r in rows if r["kind"] != "random"] == plain
    n = len(rows) - len(plain)
    assert n == 3 and side["SitesByKind"]["random"] == n
    assert side["RandomShare"] == 0.5 and side["RandomSeed"] == 4
    assert {r["rank"] for r in rows if r["kind"] == "random"} == {0}
    with pytest.raises(ValueError, match="random share"):
        WS.write_sites(surf, tmp_path / "d", 1.0)
    assert not (tmp_path / "d").exists()


# ------------------------------------------------------- fix sites and queue


def _ring_run(
    tmp_path: Path, steps: list[str]
) -> tuple[Path, list[dict[str, Any]], np.ndarray]:
    """dseg on the synthetic aseg of test_white_dseg, after changes to the
    label edits, given by name: "ring" (a diff that holds the ring and its
    hole with their input labels), "accept:<fix id>" (paint the fix's voxels
    with the fix's labels: the choice "accept the fix" of an override site),
    "move" (paint the rod 2 voxels lower). Returns the dseg, its fix sites
    and the fix diff."""
    from edits_helpers import move_rod, ring_edits, write_edits
    from test_white_dseg import VOX, synthetic_aseg

    from baillarger import bids, fix_diff, white_dseg
    from baillarger import label_edits as LE

    a = synthetic_aseg()
    A = np.diag([*VOX, 1.0])
    src = tmp_path / "in" / "sub-T01_ses-S1_aseg.nii.gz"
    if not src.exists():
        src.parent.mkdir(parents=True)
        nib.save(nib.nifti1.Nifti1Image(a, A), src)
    out = tmp_path / "deriv"
    ep = LE.bids_path(out, bids.entities(src), "R")
    e = LE.read(ep) if ep.exists() else LE.empty()
    for name in steps:
        if name == "ring":
            e = ring_edits(a)
        elif name == "move":
            e = move_rod(e, a)
        elif name.startswith("accept:"):
            dseg = white_dseg.dseg_path(out, bids.entities(src))
            diff = fix_diff.read_diff(white_dseg.output_paths(dseg)["diff"], a.shape)
            idx, new = fix_diff.fix_voxels(diff, int(name.split(":")[1]))
            ijk = np.stack(np.unravel_index(idx, a.shape), 1)
            e, _ = LE.paint(e, a, ijk, new)
    write_edits(ep, e, a.shape, A)
    w = white_dseg.write_wm_topo(src, out, ep)
    diff = fix_diff.read_diff(w["diff"], a.shape)
    seg = np.asarray(nib.nifti1.load(w["dseg"]).dataobj)
    fx = np.asarray(nib.nifti1.load(w["fixes"]).dataobj)
    rows = WS.fix_sites(
        fix_diff.read_table(w["table"]), seg, white_dseg.FILLED_LABELS["R"], fx
    )
    return w["dseg"], rows, diff


def test_an_override_is_a_site_until_its_fix_is_in_the_edits(tmp_path: Path) -> None:
    _, rows, _ = _ring_run(tmp_path, ["ring"])
    over = [r for r in rows if r["kind"] == "override"]
    assert len(over) == 1 and (over[0]["i"], over[0]["k"]) == (27, 25)
    # the fix's labels written into the edits: the next run has no override
    _, rows, _ = _ring_run(tmp_path, [f"accept:{over[0]['fix']}"])
    assert not [r for r in rows if r["kind"] == "override"]
    # an edit that moves the rod moves the fix: the site is back
    _, rows, _ = _ring_run(tmp_path, ["move"])
    over2 = [r for r in rows if r["kind"] == "override"]
    assert len(over2) == 1 and over2[0]["k"] == 23


def test_the_queue_order() -> None:
    m = [dict(kind="misfacing", fix=0, wall=0, n=k) for k in range(2)]
    f = [
        dict(kind="handle-fix", fix=5, wall=12),
        dict(kind="override", fix=7, wall=1),
        dict(kind="handle-fix", fix=3, wall=40),
        dict(kind="override", fix=2, wall=0),
    ]
    c = [dict(kind="crease", fix=0, wall=0)]
    q = WS.queue(m, f, c)
    assert [(r["kind"], r["fix"]) for r in q] == [
        ("override", 2),
        ("override", 7),
        ("misfacing", 0),
        ("misfacing", 0),
        ("crease", 0),
        ("handle-fix", 3),
        ("handle-fix", 5),
    ]
    assert [r["rank"] for r in q] == list(range(1, 8))
    assert {r["excised"] for r in q} == {None}


def test_the_sites_at_an_excision_are_last_but_an_override_is_not() -> None:
    exc = np.zeros((20, 20, 20), bool)
    exc[10, 10, 10] = True
    h = WS.EXCISION

    def row(kind: str, i: int, fix: int = 0) -> dict[str, Any]:
        return dict(kind=kind, i=i, j=10, k=10, fix=fix, wall=20)

    m = [row("misfacing", 10), row("misfacing", 10 + h), row("misfacing", 11 + h)]
    f = [row("handle-fix", 1, 4), row("override", 10, 2)]
    q = WS.queue(m, f, [row("crease", 9 - h)], excised=exc)
    assert [(r["kind"], r["i"], r["excised"]) for r in q] == [
        ("override", 10, 1),
        ("misfacing", 11 + h, 0),
        ("crease", 9 - h, 0),
        ("handle-fix", 1, 0),
        ("misfacing", 10, 1),
        ("misfacing", 10 + h, 1),
    ]
    assert [r["rank"] for r in q] == list(range(1, 7))


# ---------------------------------------------------------------- creases


def _key(lo: tuple[int, int, int], step: tuple[int, int, int], shape: Any) -> int:
    return int(edge_key(np.ravel_multi_index(lo, shape), np.array([step]))[0])


def hinge(at: tuple[int, int, int], shape: Any) -> tuple[Float, Int, Int]:
    """Two faces folded flat back on each other (about 169 degrees), as at
    the tip of a strand one voxel thick: they share an edge at x = at_x - 1,
    and the vertices opposite it lie 0.1 voxel above and below the grid
    point at (the tip), on the grid edges through it along k. Vertices,
    faces and the vertices' grid-edge keys."""
    x, y, z = at
    v = np.array(
        [[x - 1, y - 0.4, z], [x - 1, y + 0.4, z], [x, y, z + 0.1], [x, y, z - 0.1]],
        float,
    )
    keys = np.array(
        [
            _key((x - 1, y - 1, z), (0, 1, 0), shape),
            _key((x - 1, y, z), (0, 1, 0), shape),
            _key((x, y, z), (0, 0, 1), shape),
            _key((x, y, z - 1), (0, 0, 1), shape),
        ],
        np.int64,
    )
    return v, np.array([[0, 1, 2], [1, 0, 3]], np.int64), keys


def test_tips_are_the_nearer_end_of_each_vertex_grid_edge() -> None:
    shape = (8, 8, 8)
    keys = np.array(
        [_key((2, 3, 4), (0, 0, 1), shape), _key((2, 3, 4), (1, 1, 0), shape)]
    )
    v = np.array([[2, 3, 4.1], [2.8, 3.8, 4.0]])
    near, dist = WS.tips(v, keys, shape)
    assert near.tolist() == [[2, 3, 4], [3, 4, 4]]
    assert np.allclose(dist, [0.1, 0.2 * np.sqrt(2)])


def test_creases_find_the_folded_edge_and_its_tip() -> None:
    shape = (12, 12, 12)
    v, f, keys = hinge((6, 5, 5), shape)
    C = WS.creases(v, f, v * 0.16, keys, shape)
    assert C.edges.tolist() == [[0, 1]] and C.faces.tolist() == [[0, 1]]
    assert C.tip.tolist() == [[6, 5, 5]]
    assert np.allclose(C.mid, [[5, 5, 5]])
    assert 168 < C.degrees[0] < 169
    # past the cut-off: no crease
    assert len(WS.creases(v, f, v, keys, shape, fold_cos=-0.99).cos) == 0
    assert not WS.misfacing(v, f).any()


@pytest.mark.parametrize("near", [False, True])
@pytest.mark.parametrize("in_wm", [False, True])
def test_a_crease_is_its_own_site_or_joins_a_misfacing_site(
    near: bool, in_wm: bool
) -> None:
    """A sheet with one fold (a misfacing site) and a crease hinge: far from
    the fold, the crease is a site of its own at its tip; within GROUP
    voxels of a misfacing face, it joins that site. The proposal follows
    whether the tip is in the WM mask."""
    v, f = sheet(16)
    fold(v, f, (3, 3), 16)
    shape = (24, 24, 12)
    tip = (6, 6, 6) if near else (14, 14, 8)
    hv, hf, hk = hinge(tip, shape)
    V = np.r_[v, hv]
    F = np.r_[f, hf + len(v)]
    keys = np.r_[np.zeros(len(v), np.int64), hk]
    seg = np.zeros(shape, np.int16)
    seg[:, :, :5] = 41
    seg[tip] = 41 if in_wm else 0
    fx = np.zeros(shape, np.uint8)
    B = WS.find_sites(v, f, v * 0.16, keys[: len(v)], seg, (41,), fx)
    S = WS.find_sites(V, F, V * 0.16, keys, seg, (41,), fx)
    # the fold in the plane is creased too (its creases join its site)
    assert S.crease_edges == B.crease_edges + 1
    joined = sum(r["creases"] for r in S.rows)
    if near:
        assert S.crease_rows == [] and joined == S.crease_edges
        return
    assert joined == B.crease_edges
    (row,) = S.crease_rows
    assert row["kind"] == "crease" and (row["i"], row["j"], row["k"]) == tip
    assert row["faces"] == 0 and row["fix"] == 0 and row["creases"] == 1
    want = "remove-strand" if in_wm else "fill-gap"
    assert row["proposal"] == want and 168 < row["crease_angle"] < 169
