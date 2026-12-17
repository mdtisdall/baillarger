"""The contact with the cortex label in the review pane (baillarger.viewer.review,
baillarger.viewer.outlines), on a phantom made by the real commands without the
topology correction: a slab of WM in cortex with a tunnel (its wall is a fill) and
a thin bridge (its wall is a cut)."""

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest

from baillarger import contact_sites as CS
from baillarger import label_edits as LE
from baillarger import white_dseg, white_surf
from baillarger import wm_edits as E
from baillarger import wm_sites as WS
from baillarger.viewer import outlines as VO
from baillarger.viewer import review as VR
from baillarger.viewer.columns import decode

VOX = (0.2, 0.16, 0.16)
AFF = np.diag([*VOX, 1.0])
ENTS = dict(sub="T01", ses="S1")


def phantom() -> np.ndarray:
    a = np.full((34, 24, 20), 42, np.int16)
    a[4:30, 4:20, 6:12] = 41
    a[:, 20:] = 0  # outside medium at one side of the slab: the contact's border
    a[7:10, 9:12, 6:12] = 42  # the tunnel
    a[18, 10, 12:15] = a[27, 10, 12:15] = a[18:28, 10, 14] = 41  # the bridge
    return a


@pytest.fixture(scope="module")
def surf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("pane")
    anat = d / "in" / "sub-T01" / "ses-S1" / "anat"
    anat.mkdir(parents=True)
    src = anat / "sub-T01_ses-S1_desc-aseg_dseg.nii.gz"
    nib.save(nib.nifti1.Nifti1Image(phantom(), AFF), src)
    root = d / "deriv"
    dseg = white_dseg.write_wm_topo(src, root, correct=False)["dseg"]
    out = white_surf.write_white_surface(dseg, root, 8).paths["surf"]
    WS.write_sites(out)
    return out


@pytest.fixture
def review(surf: Path, tmp_path: Path) -> Iterator[VR.Review]:
    dseg = surf.with_name("sub-T01_ses-S1_desc-wmtopo_dseg.nii.gz")
    lab = np.asarray(nib.nifti1.load(dseg).dataobj)
    rv = VR.Review(
        WS.sites_paths(surf)["table"],
        E.edits_paths(tmp_path, ENTS)["log"],
        LE.bids_path(tmp_path, ENTS, "R"),
        dseg,
        lambda: lab,
        AFF,
        lambda n, seed: [],
        surface=surf,
        device="cpu",
    )
    rv.start(0, None)
    try:
        yield rv
    finally:
        rv.close()


def site(rv: VR.Review, kind: str, move: str | None = None) -> dict[str, Any]:
    """The first site of the kind (and move), opened."""
    for r in rv.rows:
        if r["kind"] == kind and (move is None or r["move"] == move):
            out: dict[str, Any] = rv.next(VR.site_id((r["i"], r["j"], r["k"])))["site"]
            return out
    raise AssertionError(f"no {kind} site")


def finished(rv: VR.Review, out: dict[str, Any], job: Any) -> dict[str, Any]:
    t0 = time.time()
    while out["status"] == "running":
        assert time.time() - t0 < 120
        time.sleep(0.05)
        out = job(out["job"])
    assert out["status"] == "done", out
    return out


def edited(rv: VR.Review) -> np.ndarray:
    e = LE.read(rv.edits, shape=rv.shape, affine=AFF, hemisphere="R")
    out: np.ndarray = LE.apply(rv.labels(), e)
    return out


def test_a_handle_site_gives_its_wall(review: VR.Review) -> None:
    rv = review
    q = rv.queue()
    assert q["corrected"] is False and "--uncorrected" in rv.regenerate_argv()
    for move, label in (("fill", 42), ("cut", 41)):
        s = site(rv, "contact-handle", move)
        wall = np.array(s["wall"])
        assert s["move"] == move
        # at the wall, or next to it where another site has the wall's voxel
        assert np.abs(wall - s["voxel"]).max(1).min() <= 1
        assert np.all(rv.labels()[tuple(wall.T)] == label)
        (row,) = [r for r in q["sites"] if r["id"] == s["id"]]
        assert row["size"] == f"{len(wall)} vox"
        p = rv.preview(s["id"], VR.APPLY, {})
        assert p["status"] == "done" and p["answer"] == s["wall"]
        assert p["correction"] == [] and not p["overrides"]
    s = site(rv, "contact-border")
    assert s["wall"] is None and s["move"] is None and s["length_mm"] > 0
    assert s["beyond"] == ["outside"]


def test_the_sites_at_an_excision_are_last(
    surf: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An excised voxel in the tunnel: the fill site, first without a map, comes
    after the cut site, each with its own wall, and the pane marks it."""
    table = WS.sites_paths(surf)["table"]
    before, side = WS.read_sites(table)
    assert "ExcisionSites" not in side and {r["excised"] for r in before} == {None}
    m = np.zeros(phantom().shape, np.uint8)
    m[8, 10, 9] = 1
    emap = tmp_path / "map.nii.gz"
    nib.save(nib.nifti1.Nifti1Image(m, AFF), emap)
    monkeypatch.setattr(WS, "excision_map", lambda labels: emap)
    p = WS.write_sites(surf, tmp_path / "out")
    rows, side = WS.read_sites(p["table"])
    at = [bool(r["excised"]) for r in rows]
    assert at == sorted(at) and side["ExcisionSites"] == sum(at) > 0
    assert str(emap) in side["Sources"]

    def key(r: dict[str, Any]) -> tuple[int, ...]:
        return r["i"], r["j"], r["k"]

    # the same sites, each part in the order without the map
    old = [key(r) for r in before]
    near = {key(r) for r in rows if r["excised"]}
    want = [v for v in old if v not in near] + [v for v in old if v in near]
    assert [key(r) for r in rows] == want
    moves = [r["move"] for r in rows if r["kind"] == "contact-handle"]
    assert moves == ["cut", "fill"]
    lab = np.asarray(
        nib.nifti1.load(
            surf.with_name("sub-T01_ses-S1_desc-wmtopo_dseg.nii.gz")
        ).dataobj
    )
    walls = WS.read_walls(p["table"])
    for r in rows:
        if r["kind"] == "contact-handle":
            w = walls["index"][walls["site"] == r["rank"]]
            assert len(w) == r["wall"]
            assert set(lab.flat[w]) == {42 if r["move"] == "fill" else 41}
    # a table written before the column is read
    lines = [x.rsplit("\t", 1)[0] for x in p["table"].read_text().splitlines()]
    p["table"].write_text("\n".join(lines) + "\n")
    assert WS.read_sites(p["table"])[0] == [dict(r, excised=None) for r in rows]
    # a map on another grid is refused
    nib.save(nib.nifti1.Nifti1Image(m[1:], AFF), emap)
    with pytest.raises(ValueError, match="grid"):
        WS.write_sites(surf, tmp_path / "out")


def test_the_pane_marks_a_site_at_an_excision(review: VR.Review) -> None:
    rv = review
    s = site(rv, "contact-handle")
    assert s["excised"] is None
    (r,) = [r for r in rv.order if VR.site_id((r["i"], r["j"], r["k"])) == s["id"]]
    r["excised"] = 3
    (row,) = [x for x in rv.queue()["sites"] if x["id"] == s["id"]]
    assert row["excised"] == 3 and rv.next(s["id"])["site"]["excised"] == 3


def test_the_walls_close_every_handle_and_undo_opens_them(review: VR.Review) -> None:
    rv = review
    assert CS.contact_handles(rv.labels(), "R") == 2
    for k, (move, label) in enumerate((("fill", 41), ("cut", 42))):
        s = site(rv, "contact-handle", move)
        out = rv.answer(s["id"], VR.APPLY, {}, 1.5)
        assert out["edited"] == len(s["wall"])
        assert np.all(edited(rv)[tuple(np.array(s["wall"]).T)] == label)
        assert CS.contact_handles(edited(rv), "R") == 1 - k
        a = E.read_log(rv.log.path).records[-1]
        assert a["Choice"] == "apply-wall" and a["Params"] == {"Move": move}
    rv.undo_last()
    assert CS.contact_handles(edited(rv), "R") == 1


def test_a_cut_takes_the_label_of_the_nearest_voxel_outside(review: VR.Review) -> None:
    rv = review
    s = site(rv, "contact-handle", "cut")
    lab = np.array(rv.labels())
    i, j, k = s["wall"][0]
    lab[i, j - 1, k] = 0
    rv.labels = lambda: lab
    _, v, new = rv._wall((s["voxel"][0], s["voxel"][1], s["voxel"][2]))
    assert v.tolist() == s["wall"] and set(new.tolist()) <= {0, 42}
    want = lab.copy().astype(np.int64)
    cut = np.zeros(lab.shape, bool)
    cut[tuple(v.T)] = True
    white_dseg.relabel_cuts(want, cut, ~np.isin(lab, [41]) & ~cut, VOX)
    assert new.tolist() == want[tuple(v.T)].tolist()


def test_the_wall_is_a_choice_of_a_handle_site_only(review: VR.Review) -> None:
    s = site(review, "contact-border")
    with pytest.raises(ValueError, match="not a contact-handle site"):
        review.preview(s["id"], VR.APPLY, {})
    with pytest.raises(ValueError, match="not a contact-handle site"):
        review.answer(s["id"], VR.APPLY, {}, 1.0)


def test_the_previews_have_no_correction(review: VR.Review) -> None:
    """Strokes that close a loop of WM: with the correction, a fix; here none."""
    rv = review
    s = site(rv, "contact-handle", "fill")
    arch = [(12, 16, 12), (12, 16, 13), (13, 16, 13), (14, 16, 13), (14, 16, 12)]
    strokes = [dict(label=41, voxels=[list(v) for v in arch])]
    p = finished(rv, rv.preview(s["id"], VR.MANUAL, {}, strokes), rv.job)
    assert sorted(p["answer"]) == sorted(map(list, arch)) and p["correction"] == []
    with_ = VR.WmChoices("R", VOX)
    ch = VR.Answer(np.array(arch), np.full(len(arch), 41), {})
    box, lo = rv.window((13, 16, 12), {}, ch.voxels)
    q = with_.preview(box, lo, (13, 16, 12), VR.MANUAL, {}, ch)
    assert len(q.correction)


def test_the_surface_preview_marks_the_contact(review: VR.Review) -> None:
    """Outside medium painted on the slab's top and a bump of WM in it: the new
    blocks' vertices are at the cortex label where an end of their edge is."""
    rv = review
    x = np.indices(rv.shape)
    bump = (np.abs(x[0] - 13) <= 1) & (np.abs(x[1] - 14) <= 1) & (x[2] == 12)
    air = (np.abs(x[0] - 13) <= 4) & (np.abs(x[1] - 14) <= 4) & (x[2] >= 12)
    strokes = [
        dict(label=0, voxels=np.argwhere(air).tolist()),
        dict(label=41, voxels=np.argwhere(bump).tolist()),
    ]
    out = finished(rv, rv.surface_preview(strokes), rv.surface_job)
    head, a = decode(rv.surface_mesh(out["job"]))
    lab = np.array(rv.labels())
    lab[air], lab[bump] = 0, 41
    v, c = a["v"].reshape(-1, 3), a["c"].astype(bool)
    ends = [np.floor(v).astype(int), np.ceil(v).astype(int)]
    want = np.any([lab[tuple(q.T)] == 42 for q in ends], axis=0)
    assert len(v) and np.array_equal(c, want) and 0 < c.sum() < len(c)
    # the cut: the contact's segments first, and their number in the header
    r = rv.sjobs.get(out["job"])
    mm = 13 * VOX[0]
    body, hdr = rv.surface_cut(out["job"], 0, mm)
    seg = np.frombuffer(body, "<f4").reshape(-1, 2, 3)
    on = [
        VO.plane_cut(m.v.astype(float) * VOX, m.f[m.contact], 0, mm)
        for m in r["preview"].values()
    ]
    n = int(hdr["X-Contact-Segments"])
    assert 0 < n < len(seg)
    assert np.array_equal(seg[:n], np.concatenate(on).astype(np.float32))


@pytest.mark.parametrize("limit", [VO.FACE_LIMIT, 0])
def test_the_outline_gives_the_contact_first(surf: Path, limit: int) -> None:
    W = white_surf.WhiteSurface.load(surf)
    assert W.contact is not None
    v = np.asarray(W.v, float) * VOX
    n = len(v)
    lo, hi = np.asarray(W.v).min(0), np.asarray(W.v).max(0)
    table = np.array([[0, 0, 0, 0, n, 0, len(W.f), *lo, *hi]])
    o = VO.Outlines(v, W.f, table, AFF, v, W.f, limit, W.contact, np.arange(n))
    x = 8 * VOX[0]
    cut = o.cut(0, x, [0, 0, 0], [9, 9, 9])
    assert cut.source == ("true" if limit else "overview") and cut.contact is not None
    on = W.contact_faces
    want = [VO.plane_cut(v, W.f[k], 0, x) for k in (on, ~on)]
    assert cut.contact == len(want[0])
    assert np.array_equal(cut.segments, np.concatenate(want).astype(np.float32))
    assert VO.contact_header(cut) == {"X-Contact-Segments": str(len(want[0]))}
    none = VO.Outlines(v, W.f, table, AFF, v, W.f, limit).cut(0, x, [0] * 3, [9] * 3)
    assert none.contact is None and VO.contact_header(none) == {}
