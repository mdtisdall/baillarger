"""Tests of the grow brush's route in the review (docs/plans/label-editing.md,
Part 6)."""

import time
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pytest
from edits_helpers import edits, write_dseg_sidecar, write_edits
from test_viewer_review import SHAPE, A, diff, files, paint_only, paint_strokes

from baillarger.viewer import review as VR

__all__ = ["files"]  # the fixture

X_TRUE = 12  # the true WM ends at x = 12; the dseg's WM runs to x = 16


def write_echoes(tmp: Path) -> list[Path]:
    """Echoes 2 and 3: bright in the true WM (x < X_TRUE inside the dseg's WM
    box), dark elsewhere, with noise."""
    rng = np.random.default_rng(0)
    true = np.zeros(SHAPE, bool)
    true[3:X_TRUE, 3:15, 3:13] = True
    out = []
    for k, (hi, lo) in enumerate(((2000.0, 900.0), (1500.0, 800.0)), start=2):
        e = np.where(true, hi, lo) * np.exp(0.03 * rng.standard_normal(SHAPE))
        p = tmp / f"echo-{k}.nii"
        nib.save(nib.nifti1.Nifti1Image(e.astype(np.float32), A), p)
        out.append(p)
    return out


def grow_review(files: dict[str, Path], echoes: list[Path] | None) -> VR.Review:
    rv = paint_only(files)
    rv.echo_paths = echoes
    return rv


def strokes() -> Any:
    """Outside (0) strokes on z = 5, 8, 11 over the wrong part of the WM."""
    vs = []
    for z in (5, 8, 11):
        vs.append((0, [(x, y, z) for x in (13, 14) for y in range(5, 13)]))
    return paint_strokes(*vs)


def wait(rv: VR.Review, out: dict[str, Any], timeout: float = 60) -> dict[str, Any]:
    t0 = time.time()
    while out["status"] == "running" and time.time() - t0 < timeout:
        time.sleep(0.05)
        out = rv.get("/review/grow", dict(job=out["job"]))
    return out


def test_grow_proposes_and_writes_nothing(
    files: dict[str, Path], tmp_path: Path
) -> None:
    rv = grow_review(files, write_echoes(tmp_path))
    q = rv.queue()
    assert q["grow"] is True and q["grow_off"] is None
    out = wait(rv, rv.post("/review/grow", dict(strokes=strokes())))
    assert out["status"] == "done", out
    assert not files["edits"].exists()  # nothing written
    v = np.asarray(out["voxels"])
    lab = np.asarray(out["labels"])
    assert len(v) and set(lab.tolist()) <= {0, 41}
    # the wrong part of the WM (x 13 and 14 under the strokes' slices) goes
    assert np.all(lab[(v[:, 0] >= 13) & (v[:, 0] <= 14)] == 0)
    # nothing of the true WM changes, away from its boundary
    assert not np.any(v[:, 0] < X_TRUE - 1)
    assert out["settings"] == dict(band=3, beta=130.0, sigma=1.0, zone=4)


def test_an_accepted_proposal_is_one_paint_and_one_undo(
    files: dict[str, Path], tmp_path: Path
) -> None:
    rv = grow_review(files, write_echoes(tmp_path))
    out = wait(rv, rv.post("/review/grow", dict(strokes=strokes())))
    by: dict[int, list[Any]] = {}
    for v, lab in zip(out["voxels"], out["labels"], strict=True):
        by.setdefault(lab, []).append(v)
    acc = [dict(label=lab, voxels=vs) for lab, vs in by.items()]
    r = rv.post("/review/paint", dict(strokes=acc))
    assert r["undo_depth"] == 1 and r["voxels"] == len(out["voxels"])
    got = diff(files)
    assert got == {
        tuple(v): lab for v, lab in zip(out["voxels"], out["labels"], strict=True)
    }
    assert rv.post("/review/undo", {})["undo_depth"] == 0
    assert diff(files) == {}


def test_grow_is_off_without_echoes_and_refuses_the_eraser(
    files: dict[str, Path], tmp_path: Path
) -> None:
    rv = grow_review(files, None)
    q = rv.queue()
    assert q["grow"] is False and "echoes 2 and 3" in q["grow_off"]
    with pytest.raises(ValueError, match="echoes 2 and 3"):
        rv.post("/review/grow", dict(strokes=strokes()))
    rv = grow_review(files, write_echoes(tmp_path))
    with pytest.raises(ValueError, match="eraser"):
        rv.post("/review/grow", dict(strokes=paint_strokes(("input", [(13, 6, 5)]))))
    with pytest.raises(ValueError, match="paint menu"):
        rv.post("/review/grow", dict(strokes=paint_strokes((7, [(13, 6, 5)]))))


def test_grow_sees_the_labels_on_the_screen(files: dict[str, Path]) -> None:
    """The current labels of a grow are the dseg's labels with the pending
    edits: a voxel of the dseg's copy of the edits that the current edits
    do not have (left out, or removed by the eraser) has its input label."""
    v = (14, 6, 5)  # input 41
    lab = np.asarray(nib.nifti1.load(files["dseg"]).dataobj).copy()
    lab[v] = 0  # the dseg was made with the edit (14, 6, 5): 0
    nib.save(nib.nifti1.Nifti1Image(lab, A), files["dseg"])
    write_edits(files["copy"], edits({v: 0}, SHAPE), SHAPE, A)
    write_edits(files["edits"], edits({}, SHAPE), SHAPE, A)
    rv = paint_only(files)
    lo = (10, 3, 3)
    got = rv._current_box(rv._pending(rv._read_edits()), (lo, (18, 9, 8)))
    want = lab[10:18, 3:9, 3:8].copy()
    want[v[0] - lo[0], v[1] - lo[1], v[2] - lo[2]] = 41
    assert np.array_equal(got, want)


def grow_logged(files: dict[str, Path], tmp_path: Path, log: Path | None) -> VR.Review:
    write_dseg_sidecar(files["dseg"], files["input"])
    return VR.Review(
        None,
        None,
        files["edits"],
        files["dseg"],
        lambda: np.asarray(nib.nifti1.load(files["dseg"]).dataobj),
        A,
        None,
        echoes=write_echoes(tmp_path),
        grow_log=log,
    )


def grow_paint_undo(rv: VR.Review) -> dict[str, Any]:
    """A grow, the paint that accepts its proposal, and an undo: the grow's
    answer."""
    out = wait(rv, rv.post("/review/grow", dict(strokes=strokes())))
    acc = [
        dict(
            label=lab,
            voxels=[
                v for v, b in zip(out["voxels"], out["labels"], strict=True) if b == lab
            ],
        )
        for lab in sorted(set(out["labels"]))
    ]
    rv.post("/review/paint", dict(strokes=acc, grow_job=out["job"]))
    rv.post("/review/undo", {})
    return out


def test_without_grow_log_no_grow_log_is_written(
    files: dict[str, Path], tmp_path: Path
) -> None:
    """Without --grow-log: after a grow, a paint and an undo, nothing but the
    edits is written next to the edits file, and no grow log anywhere."""
    rv = grow_logged(files, tmp_path, None)
    assert rv.grow_log is None
    grow_paint_undo(rv)
    assert not [p for p in tmp_path.rglob("*") if "growlog" in p.name]
    assert not list(tmp_path.rglob("*.jsonl"))
    rv.close()


def test_the_grow_log(files: dict[str, Path], tmp_path: Path) -> None:
    """With --grow-log PATH: a grow, its accept and an undo each write one
    line into PATH; the sidecar is written with the first line."""
    import argparse
    import json

    from baillarger.bids import read_sidecar, sidecar_path

    ap = argparse.ArgumentParser()
    VR.add_arguments(ap)
    path = tmp_path / "debug" / "grow.jsonl"
    path.parent.mkdir()
    assert ap.parse_args(["--grow-log", str(path)]).grow_log == path
    rv = grow_logged(files, tmp_path, path)
    assert rv.grow_log is not None and not path.exists()
    out = grow_paint_undo(rv)
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    assert [x["event"] for x in lines] == ["grow", "paint", "undo"]
    g, p, u = lines
    assert g["job"] == out["job"] and g["proposal"]["voxels"] == out["voxels"]
    assert g["proposal"]["labels"] == out["labels"]
    assert sum(len(s["voxels"]) for s in g["strokes"]) == 3 * 2 * 8
    assert p["grow_job"] == out["job"] and p["voxels"] == len(out["voxels"])
    assert p["undo_depth"] == 1 and u == dict(
        u, voxels=len(out["voxels"]), undo_depth=0
    )
    side = read_sidecar(sidecar_path(path), VR.GROW_LOG_SPEC)
    assert side["Edits"] == str(files["edits"]) and side["Hemisphere"] == "R"
    rv.close()


def test_a_paint_back_to_the_dseg_s_own_edit_is_written(files: dict[str, Path]) -> None:
    """The dseg was made with the edit (14, 6, 5): 0, and the current diff
    does not have it (the screen shows the input label 41 there). A paint of
    0 there is an edit, as the screen shows a change."""
    v = (14, 6, 5)
    lab = np.asarray(nib.nifti1.load(files["dseg"]).dataobj).copy()
    lab[v] = 0
    nib.save(nib.nifti1.Nifti1Image(lab, A), files["dseg"])
    write_edits(files["copy"], edits({v: 0}, SHAPE), SHAPE, A)
    write_edits(files["edits"], edits({}, SHAPE), SHAPE, A)
    rv = paint_only(files)
    out = rv.post("/review/paint", dict(strokes=paint_strokes((0, [v]))))
    assert out == dict(voxels=1, undo_depth=1) and diff(files) == {v: 0}


def test_a_proposal_gives_only_paint_labels_and_can_be_accepted(
    files: dict[str, Path], tmp_path: Path
) -> None:
    """A tissue next to the strokes with a label that the user cannot paint
    (49, as a thalamus; its own intensity) is a barrier to the growth, and
    its label is never proposed: the proposal is accepted as one paint."""
    lab = np.asarray(nib.nifti1.load(files["dseg"]).dataobj).copy()
    lab[18:, 3:15, 3:13] = 49  # outside the area (x 10 to 17)
    nib.save(nib.nifti1.Nifti1Image(lab, A), files["dseg"])
    echoes = write_echoes(tmp_path)
    for p in echoes:  # x >= 15 looks like the 49 tissue
        e = np.asarray(nib.nifti1.load(p).dataobj).copy()
        e[15:, 3:15, 3:13] = 4000.0
        nib.save(nib.nifti1.Nifti1Image(e, A), p)
    rv = grow_review(files, echoes)
    out = wait(rv, rv.post("/review/grow", dict(strokes=strokes())))
    assert out["status"] == "done", out
    menu = {m["value"] for m in VR.menu("R")} - {VR.ERASER}
    assert out["labels"] and set(out["labels"]) <= menu
    by: dict[int, list[Any]] = {}
    for v, b in zip(out["voxels"], out["labels"], strict=True):
        by.setdefault(b, []).append(v)
    r = rv.post(
        "/review/paint",
        dict(strokes=[dict(label=b, voxels=vs) for b, vs in by.items()]),
    )
    assert r["voxels"] == len(out["voxels"])
