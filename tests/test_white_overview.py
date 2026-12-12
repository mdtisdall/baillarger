"""Tests for the white surface's overview
(baillarger.white_overview.write_white_overview, WhiteOverview): written by
the overview command from a synthetic segmentation; its
guarantees, its files as ordinary GIfTI, its reader and check, and the overview
command."""

import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from nibabel.gifti.gifti import GiftiImage

from baillarger import bids, white_dseg, white_overview, white_surf
from baillarger import decimate as D
from baillarger.mesh import topology

# One xdist worker for the whole module: its module-scoped fixtures cost more
# to build than its tests take, so a worker that gets one of its tests would
# build them again (scripts/check: --dist loadgroup).
pytestmark = pytest.mark.xdist_group("test_white_overview")

AFF = np.array([[0.2, 0, 0, -3.0], [0, 0.16, 0, 2.0], [0, 0, 0.2, 5.0], [0, 0, 0, 1.0]])
EPS = 0.05


@pytest.fixture(scope="module")
def surf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A right hemisphere: a WM ball round a ventricle, in cortex, and a separate
    WM block, through the dseg, surface and overview commands."""
    d = tmp_path_factory.mktemp("ov")
    x = np.indices((44, 40, 36)).astype(float)
    r = np.sqrt(((x - np.array([20.3, 19.6, 17.8])[:, None, None, None]) ** 2).sum(0))
    a = np.zeros(x.shape[1:], np.int16)
    a[r < 15] = 42
    a[r < 12] = 41
    a[r < 4] = 43
    a[36:42, 4:12, 4:30] = 41
    src = d / "in" / "sub-T01_ses-S1_aseg.nii.gz"
    src.parent.mkdir(parents=True)
    nib.save(nib.nifti1.Nifti1Image(a, AFF), src)
    white_dseg.main([str(src), "--out", str(d / "deriv")])
    anat = d / "deriv/sub-T01/ses-S1/anat"
    dseg = anat / "sub-T01_ses-S1_desc-wmtopo_dseg.nii.gz"
    out = str(d / "deriv")
    white_surf.main([str(dseg), "--out", out, "--block-cells", "8"])
    surf = anat / "sub-T01_ses-S1_hemi-R_white.surf.gii"
    white_overview.main([str(surf), "--eps", str(EPS), "--workers", "1"])
    return surf


def true_mesh(surf: Path) -> tuple[np.ndarray, np.ndarray]:
    pts, tri = GiftiImage.from_filename(str(surf)).agg_data(("pointset", "triangle"))
    return np.asarray(pts), np.asarray(tri, np.int64)


def test_the_files_and_the_guarantees(surf: Path) -> None:
    p = white_overview.overview_paths(surf)
    assert all(x.exists() for x in p.values())
    assert (
        p["carry"]
        .with_name(p["carry"].name.removesuffix(".func.gii") + ".dat")
        .exists()
    )
    side = json.loads(p["sidecar"].read_text())
    white_overview.OVERVIEW_SPEC.check(side)
    # ordinary GIfTI: embedded data, read by nibabel with nothing special
    g = GiftiImage.from_filename(str(p["overview"]))
    assert all(da.encoding == 3 for da in g.darrays)  # GZipBase64Binary
    pts, tri = g.agg_data(("pointset", "triangle"))
    ids = GiftiImage.from_filename(str(p["ids"])).darrays[0].data.astype(np.int64)
    tv, tf = true_mesh(surf)
    assert (side["Vertices"], side["Faces"]) == (len(pts), len(tri))
    assert (side["TrueVertices"], side["TrueFaces"]) == (len(tv), len(tf))
    assert len(tri) < 0.5 * len(tf)
    # the vertices are true vertices, bit for bit, in increasing order
    assert np.all(np.diff(ids) > 0)
    np.testing.assert_array_equal(pts, tv[ids])
    # the topology of the true surface
    tri = np.asarray(tri, np.int64)
    assert topology(tri, len(pts)) == topology(tf, len(tv))
    assert [q["genus"] for q in side["Pieces"]] == [0, 0]
    # every true vertex within EPS of the overview (brute force, mm)
    v = tv.astype(np.float64)
    w = np.asarray(pts, np.float64)
    best = np.full(len(v), np.inf)
    for t in tri:
        a, b, c = (np.broadcast_to(w[i], v.shape) for i in t)
        best = np.minimum(best, D.triangle_distances(v, a, b, c))
    assert best.max() <= EPS + 1e-6
    assert side["MaxDistanceMM"] <= side["EpsMM"] == EPS
    # the repair rounds are recorded; the last has no faces intersecting
    assert side["Repairs"] and side["Repairs"][-1]["intersecting_faces"] == 0


def test_the_reader_and_its_check(surf: Path, tmp_path: Path) -> None:
    ov = white_overview.WhiteOverview.load(
        white_overview.overview_paths(surf)["overview"]
    )
    W = white_surf.WhiteSurface.load(surf)
    ov.check(W)
    np.testing.assert_array_equal(ov.v, W.v[ov.vertex_ids])
    assert np.allclose(ov.affine, AFF)
    # another surface's data: refused
    d = tmp_path / "other"
    shutil.copytree(surf.parent, d)
    sc = d / surf.name.replace(".surf.gii", ".json")
    side = json.loads(sc.read_text())
    side["DataSHA256"] = {k: "0" * 64 for k in side["DataSHA256"]}
    sc.write_text(json.dumps(side))
    with pytest.raises(ValueError, match="not made from"):
        ov.check(white_surf.WhiteSurface.load(d / surf.name))


def test_the_overview_command_writes_the_same_overview(
    surf: Path, tmp_path: Path
) -> None:
    d = tmp_path / "again"
    shutil.copytree(surf.parent, d)
    s2 = d / surf.name
    for x in white_overview.overview_paths(s2).values():
        x.unlink()
    white_overview.main([str(s2), "--eps", str(EPS), "--workers", "1"])
    a = white_overview.WhiteOverview.load(
        white_overview.overview_paths(surf)["overview"]
    )
    b = white_overview.WhiteOverview.load(white_overview.overview_paths(s2)["overview"])
    np.testing.assert_array_equal(a.f, b.f)
    np.testing.assert_array_equal(a.vertex_ids, b.vertex_ids)
    np.testing.assert_array_equal(a.v, b.v)


def test_the_carried_vertices(surf: Path) -> None:
    """Each true vertex is an overview vertex or carried by exactly one face, in
    the stated order; their closest points rebuild at the carried distances,
    whose largest is MaxDistanceMM exactly."""
    p = white_overview.overview_paths(surf)
    ov = white_overview.WhiteOverview.load(p["overview"])
    side = ov.sidecar
    tv, _ = true_mesh(surf)
    n = len(tv)
    assert (
        side["Carried"]
        == side["TrueVertices"] - side["Vertices"]
        == len(ov.carried_ids)
    )
    dat = p["carry"].with_name(p["carry"].name.removesuffix(".func.gii") + ".dat")
    assert side["DataSHA256"] == {dat.name: bids.file_sha256(dat)}
    assert (
        ov.ptr[0] == 0
        and ov.ptr[-1] == len(ov.carried_ids)
        and len(ov.ptr) == len(ov.f) + 1
    )
    every = np.sort(np.r_[ov.vertex_ids, np.asarray(ov.carried_ids)])
    np.testing.assert_array_equal(every, np.arange(n))
    # faces by their sorted true vertices; carried vertices increasing in a face
    key = np.sort(ov.vertex_ids[ov.f], 1)
    assert np.all(np.lexsort((key[:, 2], key[:, 1], key[:, 0])) == np.arange(len(key)))
    ids, fc = ov.carried(np.arange(len(ov.f)))
    same = fc[1:] == fc[:-1]
    assert np.all(np.diff(ids)[same] > 0)
    # closest points on the carrying faces
    pts = white_overview.surface_points(surf)
    ids2, fc2, b0, b1, b2, d = ov.carry(np.arange(len(ov.f)), pts)
    np.testing.assert_array_equal(ids2, ids)
    np.testing.assert_array_equal(fc2, fc)
    assert d.max() == side["MaxDistanceMM"] and d.max() <= EPS
    t = ov.vertex_ids[ov.f[fc]]
    corners = [np.asarray(pts[t[:, k]], np.float64) for k in range(3)]
    q = b0[:, None] * corners[0] + b1[:, None] * corners[1] + b2[:, None] * corners[2]
    dist = np.linalg.norm(np.asarray(pts[ids], np.float64) - q, axis=1)
    np.testing.assert_allclose(dist, d, atol=1e-6 * np.abs(corners[0]).max())


def test_a_patch_reads_its_own_faces(surf: Path) -> None:
    ov = white_overview.WhiteOverview.load(
        white_overview.overview_paths(surf)["overview"]
    )
    patch = np.array([3, 0, 17, len(ov.f) - 1])
    ids, fc = ov.carried(patch)
    for k in patch:
        np.testing.assert_array_equal(
            ids[fc == k], np.asarray(ov.carried_ids[ov.ptr[k] : ov.ptr[k + 1]])
        )
