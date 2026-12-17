"""Tests for baillarger.viewer.far_regions: the far-cortex regions as a list
and a label overlay of the viewer."""

import argparse
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from test_far_cortex import gyri

from baillarger import far_cortex as FC
from baillarger.viewer import far_regions as VF
from baillarger.viewer import server as VS
from baillarger.viewer import volumes as VV

#: 0.5 mm voxels, not at the origin
AFF = np.array([[0.5, 0, 0, -10.0], [0, 0.5, 0, 4.0], [0, 0, 0.5, 2.5], [0, 0, 0, 1.0]])


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=30) as r:
        body: bytes = r.read()
        return body


def far_map(tmp_path: Path) -> Path:
    """The far-cortex map of test_far_cortex's gyri, with one more gyrus with
    no WM (two regions), on the grid AFF."""
    a = gyri()
    a[0:10, 22:30, 12:28] = 42
    src = tmp_path / "in" / "sub-T01_ses-S1_desc-excised_dseg.nii.gz"
    src.parent.mkdir(parents=True)
    nib.save(nib.nifti1.Nifti1Image(a, AFF), src)
    return FC.write_far_cortex(src, tmp_path / "deriv")["dseg"]


def test_the_rows_get_their_deepest_voxel_in_world_mm(tmp_path: Path) -> None:
    p = far_map(tmp_path)
    far = VF.FarRegions(p)
    rows = FC.read_table(p.with_name(p.name.replace(".nii.gz", ".tsv")))
    assert len(rows) == 2
    assert far.list() == dict(file=p.name, rows=far.rows)
    img = nib.load(p)
    assert isinstance(img, nib.nifti1.Nifti1Image)
    m = np.asarray(img.dataobj)
    for r, s in zip(far.rows, rows, strict=True):
        assert {k: v for k, v in r.items() if k not in ("mm", "lo", "hi")} == s
        ijk = np.argwhere(m == s["index"])
        lo = AFF[:3, :3] @ (ijk.min(0) - 0.5) + AFF[:3, 3]
        hi = AFF[:3, :3] @ (ijk.max(0) + 0.5) + AFF[:3, 3]
        assert r["lo"] == pytest.approx(lo.tolist()) and r["hi"] == pytest.approx(
            hi.tolist()
        )
        assert r["mm"] == pytest.approx(
            (AFF @ [s["i"], s["j"], s["k"], 1.0])[:3].tolist()
        )


def test_a_missing_table_or_another_file_is_an_error(tmp_path: Path) -> None:
    p = far_map(tmp_path)
    with pytest.raises(ValueError, match="not a far-cortex map"):
        VF.FarRegions(p.with_name("x.nii.gz"))
    p.with_name(p.name.replace(".nii.gz", ".tsv")).unlink()
    with pytest.raises(ValueError, match="missing"):
        VF.FarRegions(p)


def test_the_colour_table_names_each_region_and_alternates() -> None:
    t = VF.colour_table(8)
    assert list(t) == [str(i) for i in range(1, 9)]
    assert t["1"]["name"] == "far-1" and t["7"]["rgba"] == t["1"]["rgba"]
    assert len({tuple(t[str(i)]["rgba"]) for i in range(1, 7)}) == 6
    assert VF.colour_table(0) == {}


def test_the_list_and_the_map_on_the_server(tmp_path: Path) -> None:
    p = far_map(tmp_path)
    vs = VV.Volumes()
    far = VF.for_args(argparse.Namespace(far_cortex=p), vs)
    assert far is not None and VF.for_args(argparse.Namespace(), vs) is None
    srv = VS.serve(None, 0, white=object(), volumes=vs, far=far)  # type: ignore[arg-type]
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        got = json.loads(get(base + "/far/regions"))
        assert got == json.loads(json.dumps(far.list()))
        ls = json.loads(get(base + "/volume/list"))
        assert [(v["name"], v["kind"], v["table"]) for v in ls] == [
            ("farcortex", "labels", "farcortex")
        ]
        m = json.loads(get(base + "/volume/farcortex/meta"))
        assert m["table"] == VF.colour_table(2)
        assert np.allclose(m["levels"][0]["affine"], AFF)
        with pytest.raises(urllib.error.HTTPError) as e:
            get(base + "/far/other")
        assert e.value.code == 404
    finally:
        srv.shutdown()
        VS.Handler.white = None
        VS.Handler.volumes = None
        VS.Handler.far = None


def test_no_far_cortex_is_404(tmp_path: Path) -> None:
    srv = VS.serve(None, 0, white=object())  # type: ignore[arg-type]
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            get(base + "/far/regions")
        assert e.value.code == 404
    finally:
        srv.shutdown()
        VS.Handler.white = None
