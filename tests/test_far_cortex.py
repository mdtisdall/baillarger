"""Tests for baillarger.far_cortex: the cortex label far from the WM labels,
its regions and the command's files."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import numpy.typing as npt
import pytest
from edits_helpers import edits, write_edits

from baillarger import bids
from baillarger import far_cortex as FC

VOX = (0.5, 0.5, 0.5)
type Labels = npt.NDArray[np.int16]


def brute(a: Labels, vox: tuple[float, float, float], far_mm: float) -> np.ndarray:
    """The regions' voxels by the definition (docs/formats/far-cortex.md),
    pair by pair: a bool mask of the grown voxels."""
    p = np.argwhere(np.ones(a.shape, bool)) * np.asarray(vox)
    c = (a == 42).reshape(-1)
    w = np.isin(a, (41, 49, 50, 51, 52, 58, 60, 62, 192)).reshape(-1)
    d = np.full(len(p), np.inf)
    if w.any():
        d[c] = np.sqrt(((p[c][:, None] - p[w][None]) ** 2).sum(-1)).min(1)
    far = c & (d > far_mm)
    grown = np.zeros(len(p), bool)
    if far.any():
        dd = np.sqrt(((p[c][:, None] - p[far][None]) ** 2).sum(-1)).min(1)
        grown[np.flatnonzero(c)[dd <= far_mm]] = True
    return grown.reshape(a.shape)


def gyri() -> Labels:
    """A right-hemisphere slab, 0.5 mm voxels: WM below z 6, a cortex ribbon 2
    mm thick on it, a fused sulcus (two ribbons of 2.5 mm, each with its WM
    behind it), a gyrus of cortex 9 mm wide with no WM in it, and a smaller
    one 7 mm wide."""
    a = np.zeros((44, 30, 30), np.int16)
    a[:, :, :6] = 41
    a[:, :, 6:10] = 42
    # the fused sulcus: WM, 5 voxels of cortex, 5 voxels of cortex, WM
    a[2:8, :, 10:22] = 41
    a[8:18, :, 10:22] = 42
    a[18:24, :, 10:22] = 41
    # the gyri with no WM: 18 and 14 voxels wide
    a[26:44, 2:20, 10:28] = 42
    a[30:44, 22:30, 10:24] = 0
    return a


@pytest.mark.parametrize("vox", [(0.5, 0.5, 0.5), (0.16, 0.2, 0.31)])
@pytest.mark.parametrize("share", [0.002, 0.05, 0.6])
def test_sq_distance_is_scipys_exact_distance(
    vox: tuple[float, float, float], share: float
) -> None:
    from scipy import ndimage as ndi

    rng = np.random.default_rng(7)
    sites = rng.random((23, 31, 17)) < share
    sites[0, 0, 0] = True
    want = ndi.distance_transform_edt(~sites, sampling=vox) ** 2
    got = FC.sq_distance(sites, vox)
    assert got.dtype == np.float32
    assert np.allclose(got, want, rtol=1e-6, atol=1e-6)


def test_sq_distance_without_sites_is_infinite() -> None:
    assert np.all(FC.sq_distance(np.zeros((4, 5, 6), bool), VOX) == np.inf)


def test_the_regions_follow_the_definition_voxel_for_voxel() -> None:
    a = gyri()
    for far_mm in (2.0, 3.5):
        r = FC.far_regions(a, "R", VOX, far_mm)
        assert np.array_equal(r.dseg > 0, brute(a, VOX, far_mm))


def test_a_fused_sulcus_and_the_ribbon_are_not_far() -> None:
    a = gyri()
    r = FC.far_regions(a, "R", VOX)
    # the gyrus with no WM is at x 26 and up; its region grows into the ribbon
    # under it, but not to the ribbon and the sulcus at x below 24
    assert not r.dseg[:24].any()
    assert [x["index"] for x in r.rows] == [1]


def test_the_rows_are_largest_first_with_their_deepest_voxel() -> None:
    a = gyri()
    a[2:8, :, 10:22] = 0  # one bank of the sulcus loses its WM: far now
    r = FC.far_regions(a, "R", VOX, 2.4)
    assert len(r.rows) == 2
    assert [x["voxels"] for x in r.rows] == sorted(
        (x["voxels"] for x in r.rows), reverse=True
    )
    d = FC.wm_distance(a == 42, np.isin(a, (41,)), VOX)
    for x in r.rows:
        m = r.dseg == x["index"]
        assert x["voxels"] == m.sum() and x["volume_mm3"] == m.sum() * 0.125
        assert x["far_mm"] == round(float(d[m].max()), 3)
        assert d[x["i"], x["j"], x["k"]] == d[m].max() and m[x["i"], x["j"], x["k"]]
        first = np.unravel_index(np.flatnonzero(m & (d == d[m].max()))[0], a.shape)
        assert (x["i"], x["j"], x["k"]) == tuple(int(v) for v in first)


def test_without_wm_all_the_cortex_is_one_far_region() -> None:
    a = np.zeros((10, 10, 10), np.int16)
    a[2:8, 2:8, 2:8] = 42
    r = FC.far_regions(a, "R", VOX)
    assert np.array_equal(r.dseg > 0, a == 42) and r.rows[0]["far_mm"] == np.inf


def test_no_cortex_far_gives_no_regions() -> None:
    a = np.zeros((10, 10, 10), np.int16)
    a[:, :, :5] = 41
    a[:, :, 5:8] = 42
    r = FC.far_regions(a, "R", VOX)
    assert r.rows == [] and not r.dseg.any() and r.far == 0


def test_the_left_hemisphere_uses_its_labels() -> None:
    a = gyri()
    b = np.select([a == 41, a == 42], [2, 3], 0).astype(np.int16)
    assert np.array_equal(
        FC.far_regions(a, "R", VOX).dseg, FC.far_regions(b, "L", VOX).dseg
    )


def test_the_far_distance_must_be_positive() -> None:
    with pytest.raises(ValueError, match="above 0"):
        FC.far_regions(gyri(), "R", VOX, 0.0)


def _write(tmp_path: Path, a: Labels) -> Path:
    p = tmp_path / "in" / "sub-T01_ses-S1_desc-excised_dseg.nii.gz"
    p.parent.mkdir(parents=True)
    nib.save(nib.nifti1.Nifti1Image(a, np.diag([*VOX, 1.0])), p)
    return p


def test_the_command_writes_the_regions_their_table_and_sidecar(
    tmp_path: Path,
) -> None:
    a = gyri()
    src = _write(tmp_path, a)
    FC.main([str(src), "--out", str(tmp_path / "deriv")])
    anat = tmp_path / "deriv/sub-T01/ses-S1/anat"
    dseg = anat / "sub-T01_ses-S1_hemi-R_desc-farcortex_dseg.nii.gz"
    img = nib.load(dseg)
    assert isinstance(img, nib.nifti1.Nifti1Image)
    r = FC.far_regions(a, "R", VOX)
    assert np.array_equal(np.asarray(img.dataobj), r.dseg)
    assert np.asarray(img.dataobj).dtype == np.uint16
    assert np.allclose(img.affine, np.diag([*VOX, 1.0]))
    assert FC.read_table(dseg.with_name(dseg.name.replace(".nii.gz", ".tsv"))) == r.rows
    side = json.loads(bids.sidecar_path(dseg).read_text())
    FC.FAR_SPEC.check(side)
    assert side["Regions"] == 1 and side["FarMM"] == FC.FAR_MM
    assert side["CortexVoxels"] == int((a == 42).sum())
    assert side["RegionVoxels"] == int((r.dseg > 0).sum())
    assert side["Sources"] == [str(src.resolve())]
    assert (tmp_path / "deriv/dataset_description.json").exists()


def test_the_edits_apply_first(tmp_path: Path) -> None:
    a = gyri()
    src = _write(tmp_path, a)
    # a WM core in the larger gyrus, painted with the edits
    core = {
        (x, y, z): 41
        for x in range(32, 38)
        for y in range(8, 14)
        for z in range(10, 22)
    }
    e = write_edits(
        tmp_path / "edits" / "e.tsv",
        edits(core, a.shape),
        a.shape,
        np.diag([*VOX, 1.0]),
    )
    p = FC.write_far_cortex(src, tmp_path / "deriv", e)
    b = a.copy()
    for v, lab in core.items():
        b[v] = lab
    out = nib.load(p["dseg"])
    assert isinstance(out, nib.nifti1.Nifti1Image)
    got = np.asarray(out.dataobj)
    assert np.array_equal(got, FC.far_regions(b, "R", VOX).dseg)
    assert not np.array_equal(got, FC.far_regions(a, "R", VOX).dseg)
    side = json.loads(bids.sidecar_path(p["dseg"]).read_text())
    assert side["Sources"] == [str(src.resolve()), str(e.resolve())]
