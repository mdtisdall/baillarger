"""Tests for baillarger.contact_sites (the handles, the small pieces and the
border loops of the contact) and for their rows in baillarger.wm_sites."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from baillarger import contact_sites as CS
from baillarger import white_dseg, white_surf
from baillarger import wm_sites as WS
from baillarger.handles import Move

VOX = (0.2, 0.16, 0.16)


def slab(hole: int, through: int = 3) -> np.ndarray:
    """A slab of WM, all round it cortex, with a tunnel of the label hole that is
    through voxels wide (0: none)."""
    a = np.full((30, 24, 18), 42, np.int16)
    a[4:26, 4:20, 6:12] = 41
    if through:
        a[8 : 8 + through, 9 : 9 + through, 6:12] = hole
    return a


def test_a_cortex_tunnel_is_a_handle_and_its_wall_closes_it() -> None:
    a = slab(42)
    assert CS.contact_handles(a, "R") == 1
    h = CS.handle_walls(a, "R", VOX)
    (w,) = h.walls
    assert (h.handles, h.left, w.kind, w.cortex) == (1, 0, "fill", 1.0)
    assert np.all(a[tuple(w.voxels.T)] == 42)
    a[tuple(w.voxels.T)] = 41
    assert CS.contact_handles(a, "R") == 0


def test_a_thin_bridge_in_the_cortex_is_a_cut() -> None:
    """A handle of WM one voxel thick over the slab: the wall is WM."""
    a = slab(42, 0)
    a[10, 10, 12:15] = a[20, 10, 12:15] = a[10:21, 10, 14] = 41
    h = CS.handle_walls(a, "R", VOX)
    (w,) = h.walls
    assert (h.handles, h.left, w.kind) == (1, 0, "cut")
    assert np.all(a[tuple(w.voxels.T)] == 41)


def test_a_tunnel_of_outside_medium_is_no_handle_of_the_contact() -> None:
    """The solid has the handle; the contact has two holes."""
    h = CS.handle_walls(slab(0), "R", VOX)
    assert (h.walls, h.handles, h.left) == ([], 0, 0)
    # beside a cortex tunnel, only the cortex tunnel's wall is listed
    a = slab(42)
    a[19:22, 12:15, 6:12] = 0
    h = CS.handle_walls(a, "R", VOX)
    (w,) = h.walls
    assert (h.handles, h.left) == (1, 0) and w.voxels[:, 0].max() < 12


def test_a_handle_whose_wall_is_part_cortex_is_found() -> None:
    """Outside medium in the middle of the tunnel's narrow place: the wall's rim
    is not all cortex, and the count finds the wall."""
    a = slab(42)
    m = np.isin(a, white_dseg.FILLED_LABELS["R"])
    (whole,) = CS.handle_walls(a, "R", VOX).walls
    z = int(whole.voxels[0, 2])
    a[8, 10, z] = 0
    move = Move("fill", whole.voxels, 1)
    assert 0 < CS.rim_cortex(m, a == 42, move) < 1
    h = CS.handle_walls(a, "R", VOX)
    assert (h.handles, h.left, len(h.walls)) == (1, 0, 1)
    assert h.walls[0].cortex < 1


def test_the_pieces_and_border_loops_of_a_flat_sheet() -> None:
    """A 12 x 12 grid with a hole of one square, and a strip beside it."""
    n = 13
    ij = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), -1)
    v = np.c_[ij.reshape(-1, 2), np.zeros(n * n)].astype(float) * 0.5
    q = np.arange(n * n).reshape(n, n)
    c = np.stack([q[:-1, :-1], q[1:, :-1], q[1:, 1:], q[:-1, 1:]], -1)
    kind = np.zeros(c.shape[:2], int)  # 0 the sheet, 1 off it
    kind[3, 3] = 1
    kind[9, :] = 1  # rows 10 and 11 are the strip
    c, k = c.reshape(-1, 4), kind.ravel()
    f = np.concatenate([c[:, [0, 1, 2]], c[:, [0, 2, 3]]])
    on = np.r_[k, k] == 0
    outer = np.full(n * n, 42)
    outer[q[3:5, 3:5]] = 53
    outer[q[9:11]] = 0
    small, loops = CS.sheet_parts(v, f, on, outer, 42)
    (s,) = small
    assert s.area_mm2 == pytest.approx(2 * 12 * 0.25)
    assert s.length_mm == pytest.approx(2 * (2 + 12) * 0.5) and s.beyond == (0,)
    assert v[s.vertex, 0] >= 5
    hole, rim = loops
    assert hole.length_mm == pytest.approx(4 * 0.5) and hole.beyond == (53,)
    assert rim.length_mm == pytest.approx(2 * (9 + 12) * 0.5) and rim.beyond == (0,)
    assert hole.area_mm2 == 0
    none = CS.sheet_parts(v, f, np.zeros(len(f), bool), outer, 42)
    assert none == ([], [])


@pytest.fixture(scope="module")
def surf(tmp_path_factory: pytest.TempPathFactory) -> dict[bool, Path]:
    """The surface of a slab with a cortex tunnel, medium under it and a small
    patch of cortex below, with (True) and without the topology correction."""
    d = tmp_path_factory.mktemp("contact")
    a = slab(42)
    a[:, :, :6] = 0
    a[8:11, 9:12, :6] = 42
    a[18:21, 14:17, 3:6] = 42
    src = d / "in" / "sub-T01_ses-S1_aseg.nii.gz"
    src.parent.mkdir()
    nib.save(nib.nifti1.Nifti1Image(a, np.diag([*VOX, 1.0])), src)
    out = {}
    for correct in (True, False):
        root = d / f"deriv-{correct}"
        dseg = white_dseg.write_wm_topo(src, root, correct=correct)["dseg"]
        out[correct] = white_surf.write_white_surface(dseg, root, 8).paths["surf"]
    return out


def test_the_sites_of_an_uncorrected_surface(surf: dict[bool, Path]) -> None:
    p = WS.write_sites(surf[False])
    rows, side = WS.read_sites(p["table"])
    by = side["SitesByKind"]
    assert side["ContactHandlesLeft"] == 0
    assert by["contact-handle"] == side["ContactHandles"]
    assert by["contact-piece"] == 1 and by["contact-border"] >= 1
    kinds = [r["kind"] for r in rows]
    assert kinds == sorted(kinds, key=WS.KINDS.index)
    assert [r["rank"] for r in rows] == list(range(1, len(rows) + 1))
    seg = np.asarray(
        nib.nifti1.load(
            white_dseg.surface_dseg(
                json.loads(
                    surf[False]
                    .with_name(surf[False].name.replace(".surf.gii", ".json"))
                    .read_text()
                )
            )
        ).dataobj
    )
    walls = WS.read_walls(p["table"])
    assert len({(r["i"], r["j"], r["k"]) for r in rows}) == len(rows)
    for r in rows:
        w = walls["index"][walls["site"] == r["rank"]]
        assert len(w) == (r["wall"] if r["kind"] == "contact-handle" else 0)
        if r["kind"] == "contact-handle":
            assert np.ravel_multi_index((r["i"], r["j"], r["k"]), seg.shape) in w
            assert (seg.flat[w] == 42).all() == (r["move"] == "fill")
        if r["kind"].startswith("contact-") and r["kind"] != "contact-handle":
            assert r["length_mm"] > 0 and r["beyond"] == "0"
            assert (r["area_mm2"] is None) == (r["kind"] == "contact-border")


def test_a_site_takes_the_nearest_free_voxel() -> None:
    taken: set[tuple[int, ...]] = {(5, 5, 5)}
    c = np.array([5, 5, 5])
    got = [tuple(WS._free(c, taken, (9, 9, 9)).tolist()) for _ in range(7)]
    assert got[0] == (4, 5, 5) and len(taken) == 8
    d = [sum((a - 5) ** 2 for a in v) for v in got]
    assert d == [1, 1, 1, 1, 1, 1, 2]
    assert tuple(WS._free(np.array([0, 0, 0]), taken, (9, 9, 9))) == (0, 0, 0)


def test_a_corrected_surface_has_no_contact_sites(surf: dict[bool, Path]) -> None:
    p = WS.write_sites(surf[True])
    rows, side = WS.read_sites(p["table"])
    assert not [r for r in rows if r["kind"].startswith("contact-")]
    assert "ContactHandles" not in side and not len(WS.read_walls(p["table"]))
    # a table written before the contact's columns is read
    n = len(WS.COLUMNS) - 4
    old = ["\t".join(x.split("\t")[:n]) for x in p["table"].read_text().splitlines()]
    p["table"].write_text("\n".join(old) + "\n")
    again, _ = WS.read_sites(p["table"])
    assert again == rows
