"""The stream 1 review pane's server side (phase 4.2): the queue of sites
(wm-sites/1), review sessions with random sites, the site answers with their
previews, and scribbles, written to the answer log (wm-edits/1); and the
paint mode with its undo. A site answer and a paint change the labels: they
write into the label edits (label-edits/1, baillarger.label_edits), the one
diff that the dseg command reads (white_dseg --edits). The pane holds no
stream 1 logic: it calls phase 1.3's code (baillarger.wm_sites,
baillarger.wm_edits, baillarger.wm_choices, baillarger.fix_diff) and
baillarger.label_edits, and writes nothing else.

Sites. A site is its voxel (i, j, k) on the segmentation's grid; the page names
it "i,j,k". The ranked sites are the rows of the queue file, in its order (rank
1, 2, ...).

Sessions. A session starts with a random share s (0 to 1, given by the
reviewer; there is no default) and a seed. Its sites are the N ranked sites and
n random sites (wm_sites.read_random_sites with the seed), with
n = round(N s / (1 - s)), so that random sites are the share s of the session's
sites (s = 1: N random sites and no ranked one). The random sites take
positions among the ranked ones drawn with the same seed
(numpy.random.default_rng(seed).permutation); the ranked sites keep their order.
After a restart, the last session of the log is resumed: its sites are drawn
again from its share and seed, and the log gives the state of each.

State of a site in the session: answered (an answer of the session names it),
skipped (a skip record and no answer), shown (a shown record only) or
not shown. A random site's kind is "random"; the page gets kind null for it
until it is answered, so that its kind does not change how the reviewer looks
(a coordinator decision for review). Its shown record has its real kind.

Routes (Review.get, Review.post), JSON:
- GET /review/queue: the session's sites (or the ranked sites before a
  session), each {id, kind, rank, score, size, excised, state}; the session; the label
  classes of a scribble; the grid's affine; the log's path; editing and
  edits (Editing, below); corrected (No correction, below);
  regenerate_command and regenerate_off (Regenerate, below);
  outputs_changed (Outputs replaced, below). size: a contact site's size as
  text (the wall's voxels, the piece's area or the loop's length), or null.
  excised: the excised voxels near the site (wm-sites/1), or null (no excision
  map, or a random site before its answer).
- POST /review/session {random_share, seed} or {resume: true}.
- GET /review/next[?site=i,j,k]: the next site not shown (or the site named);
  the log records it as shown. {site: {id, kind, rank, voxel, mm,
  proposal, move, wall, length_mm, area_mm2, beyond, excised}} or {site: null} when the
  session has no site left. wall: the wall's voxels [[i, j, k], ...] of a
  contact-handle site, and move: fill or cut (apply-wall, below). length_mm,
  area_mm2 and beyond (the names of the labels past the border): the columns
  of a contact-piece or a contact-border site. null where the site's kind has
  none, and for a random site. proposal is
  the site's proposed choice (wm-sites/1, a site with creases), or null
  (none, or a random site).
- POST /review/skip {site}.
- POST /review/preview {site, choice, params}, or {site, choice:
  manual-paint, strokes} (Preview of strokes, below): the answer's voxels,
  the correction's voxels, whether the correction overrides the answer and
  whether the box cuts the WM (wm_choices.preview), in grid voxels; a
  preview that takes more than WAIT_S runs on as a job: {status: "running",
  job}, then GET /review/preview?job=... until {status: "done", ...} (or
  {status: "failed", error}). The previews of the choices are jobs of
  baillarger.viewer.jobs.Jobs, keyed by the site, the choice, the params and
  the SHA-256 of the edits (manual-paint: of its change), and the last
  PREVIEWS_KEPT finished previews stay in memory for polling. One runs at a
  time, in one worker process (the "spawn" context): the request reads the
  box round the site and sends only the box and the choice's arguments. The
  newest request wins: a request for another key while a preview runs stops
  the worker (terminate, join), its job fails with "replaced by a newer
  preview", and the new preview starts in a new worker. A request for the
  key that runs gets {status: "running", job}. A worker that ends without a
  result (the memory cap killed it) fails its job. The worker is a daemon
  process: it stops when the viewer ends (and at Review.close). The preview
  of accept-fix, of apply-wall, and of a manual-paint with no voxel to change,
  is computed in the request.
- POST /review/answer {site, choice, params, reviewer_seconds}: the choice's
  voxels and labels at the site, written into the label edits
  (label_edits.paint: only the voxels whose label changes from the label
  that the user sees, as for a paint), then appended to the log. If the log refuses
  the answer, the edits are written back as they were. {answer, kind, how, rank, voxels,
  edited}: edited is the number of voxels written into the edits.
- POST /review/scribble {strokes: [{class, voxels}], reviewer_seconds}:
  strokes appended to the log as one scribble. A voxel in two strokes stays in
  the later one only (the log takes a voxel in at most one stroke).
- POST /review/paint {strokes: [{label, voxels}]}: the strokes written into
  the label edits (Paint, below). {voxels, undo_depth}: voxels is the number
  of voxels whose label changed.
- POST /review/undo: the last write into the label edits of this viewer run
  undone (Undo, below). {voxels, undo_depth}, or {error} if there is nothing
  to undo.
- GET /review/pending: the pending edits (Pending, below). {voxels: [[i, j,
  k], ...], labels: [...]}.
- POST /review/surface-preview {strokes, since}: a job (Surface preview,
  below) that brings the working field to the edits and gives the preview
  of the strokes not yet submitted. {status: "running", job}, or the done
  state: {status, job, revision, since, cells, blocks, working, radius,
  solves, kept, seconds}. GET /review/surface-preview?job=&since=: the
  job's state. since (default -1): the working blocks of a revision of
  since or less are not sent again.
- GET /review/surface-preview/mesh?job=&since=: the blocks of a done job
  as binary (baillarger.viewer.columns.encode): the header {revision,
  cells, blocks: [[i, j, k, nv, nf, kind], ...]} (kind 0: working, 1:
  preview), then the float32 vertices (voxels) and the int32 faces of
  each block, and a byte for each vertex (1: at the cortex label; the
  contact's faces have three such vertices), one after another.
- GET /review/surface-preview/cut?job=&axis=&mm=: the plane cut of the
  shown blocks (viewer.outlines.plane_cut; the same float32 segment ends,
  world mm, and the same header X-Contact-Segments, as /outline).
- POST /review/editing {on: true | false}: editing on or off for this
  viewer run (Editing, below). {editing, edits}, or {error} if the dseg has
  no copy of the edits that it can read.

Outputs replaced. At start, the review records the identity (os.stat:
device, inode, mtime) of the dseg, the queue and its walls file, the dseg's
fix diff and the dseg's copy of the edits. If one of them changes while the
viewer runs (the regenerate command replaced the outputs), a paint, an
answer, an undo and /review/pending are refused with an error that says to restart
the viewer, and nothing is written: the review's labels, its queue and the
fix ids of its rows are those of the old outputs. The check is made under
the edits' file lock, before each write into the edits. /review/queue gives
the names of the changed outputs (outputs_changed), so the pane says so.

Regenerate. The regeneration is a command-line call only
(docs/plans/label-editing.md, Part 7): the user runs `python -m
baillarger.regenerate INPUT [--edits EDITS | --no-edits] --root ROOT` in a
terminal, under scripts/memguard. /review/queue gives the command for this
review as text (regenerate_command; Review.regenerate_argv): INPUT the
input labels, ROOT the derivatives root of the dseg (which must be the dseg
that the command writes), no --edits when the edits file is the standard
one (label_edits.standard_path), --edits EDITS for another file with
edits, and --no-edits for another file that is not there yet (the viewer's
edits are then empty), and --uncorrected for a dseg that was made with it
(No correction, below). If the dseg is not in a derivatives root,
regenerate_command is null and regenerate_off says why.

Editing (Part 7). The review writes into the label edits only while editing
is on. Editing is on at start when the viewer has --edits (the path in the
command is the deliberate act), and off without it: the edits file is then
the standard one of the dseg's input labels (for_white), which every viewer
on an output set of the same input labels finds. POST /review/editing sets
it for this viewer run; the page never sends a path. While editing is off, a
paint, an answer (accept-fix and manual-paint too) and an undo are refused
with an error, and nothing is written: no edits file, no root and no log
record. The reads work: the pending edits, the previews, the surface
preview and the grow proposal. Editing is not switched on if the dseg has no
copy of the edits that the review can read (an output set from before the
TSV form): the set needs a regeneration first. /review/queue gives editing
and edits (the path).

Each write holds the review's lock and is flushed to the disk before the
response (EditLog appends and fsyncs; label_edits.update replaces the files of
the edits). A write into the edits is one label_edits.update: it holds the
edits' file lock across the read, the change and the write, so that a
second viewer process on the same edits does not lose this one's voxels.
An answer's log append is the step after its write, under the same file
lock: if the log refuses the answer, the edits are written back before
another writer can write.
The review keeps the edits that it last read or wrote in memory
(label_edits.Current), so that a write reads only the sidecar while no other
writer changed the edits. A scribble is a record of the log only: it does not change the
edits. A choice and its preview read a box
round the site (Choices.half), so no response scales with the volume.

The input labels are the dseg's source: the first of its sidecar's Sources
(the excised dseg). An answer reads only the box of its voxels from them.

accept-fix (ACCEPT) is a choice of an override site only (kind override): its
voxels and labels are those of the site's fix (the row's fix id) in the dseg's
fix diff (desc-wmtopofixes_diff.npy, baillarger.fix_diff). Written into the
edits, the fix's labels are edits, so the next dseg has no override there.
Its preview gives the fix's voxels and no correction.

apply-wall (APPLY) is a choice of a contact-handle site only: the move of the
topology correction that closes the handle, which the dseg did not apply. Its
voxels are the site's wall (wm-sites/1, the walls file: wm_sites.read_walls).
A fill writes the WM label; a cut writes the label of the nearest voxel
outside the WM mask, as the correction does (white_dseg.relabel_cuts). Its
preview gives those voxels and no correction, and its Params are
{"Move": "fill" or "cut"}.

No correction. A dseg whose sidecar has Corrected false (wm-dseg/1) was made
without the topology correction, and the next one will be too: the
regenerate command has --uncorrected, the previews of the choices and of the
strokes have no correction, and the surface preview has none.

Paint. The strokes of the paint mode, each a label of the menu (menu: outside,
WM and cortex of the hemisphere, and "input", the eraser:
label_edits.INPUT) and its voxels. The strokes become voxels with the same
function as a scribble's (stroke_voxels: a voxel in two strokes keeps the
later one). A label that is not in the menu, or a voxel off the grid, refuses
the whole paint, and nothing is written. Only the voxels whose label changes
are written (label_edits.paint: from the labels that the user sees, the
dseg's labels with the pending edits; a voxel that the dseg's own edits
changed and the edits no longer have is at its input label). A paint back to
a voxel's input label, against the automatic correction, is an edit.

Undo. Every write into the edits of this viewer run (a paint, and a site
answer of any choice: accept-fix and manual-paint too) pushes the earlier
entries of the voxels that it changes on one undo stack. /review/undo writes
the top entries back (label_edits.restore) and pops them, so an undo always
reverses the last write and never brings back labels under a later one. An
undo is refused if the edits on disk are not the ones that the stack's top
write left (another writer changed them since): it would write the earlier
entries over the other writer's changes. A write that changes no voxel
pushes nothing. The stack is in memory only, for
this viewer run. An undo does not change the log: an undone answer stays in
it.

manual-paint (MANUAL) at a queue site: the page opens the paint mode, and its
submit is /review/answer {site, choice: manual-paint, strokes,
reviewer_seconds}. It writes into the edits as a paint, and the log records
the answer: the voxels of the strokes and the label each takes (the eraser's
voxels: their input label).

Preview of strokes. /review/preview {site, choice: manual-paint, strokes}
(the strokes not yet submitted, as for /review/paint; maybe none) shows what
the automatic correction would do after the pending edits and the strokes.
The change is the pending edits (Pending, below) as they would be after a
paint of the strokes (label_edits.paint, as a paint: a voxel in two strokes
keeps the later one; the eraser gives the input label), less the voxels that
keep their dseg label, and only those inside the box of the site and the
strokes, Choices.half({}) voxels each way (a pending edit farther away is
left out). It goes to Choices.preview as a change (wm_choices.preview with a
wm_choices.Change), through the worker and its jobs as the other choices'
previews: white_dseg.wm_topo on a box round the change, with the change's
voxels as edited voxels, which the correction changes last. An erased voxel
is an edited voxel in the preview too. overrides: a fix of the correction
changes a voxel of the change; cut_by_box: the box cuts the WM, so the
preview is approximate. The preview writes nothing.

Pending. The pending edits are the edits that are not yet in the dseg on
the screen: the voxels where the current edits and the dseg's copy of the
edits that it used (white_dseg.output_paths: edits) differ
(label_edits.differ), each with its label in the current edits. A voxel that
the eraser removed from the edits takes its input label. After each paint and
undo, the page asks for them again and draws them on the slice tiles; no
brick volume changes. A dseg with no copy of the edits refuses the route.

Surface preview. With a white surface (for_white; Review(surface=)), the
review keeps a working field in memory: the stored antialiased field
(white_surf.field_path, read with antialias.read_field; its sources must
include the dseg) as a blocks.PatchedSource, and the label edits that it
holds (applied). At the first request it starts from the dseg's copy of the
edits; the first job then brings it to the pending edits. The field's mask
is the dseg's WM mask (white_surf filled labels) with an overlay of label
edits: the pending edits and their corrections (as the Preview of strokes
computes them, wm_choices.preview), less the entries equal to the dseg
(surface_preview.WorkingMask).

A job of POST /review/surface-preview does two changes
(surface_preview.SurfacePreview.change). First it brings the working field
to the current edits ("kept"), and keeps that. Then it copies the working
state (the copy shares the patches; it does not copy the field) and brings
the copy to the edits after a paint of the strokes; the preview does not
change the working field. A change takes the voxels where the two edits
differ, in groups (surface_preview.groups: 26-connected cells of
2 PREVIEW_MIN_RADIUS voxels). For each group: the region round the group
(Choices.window) gives the overlay's entries (the edits and the
correction); antialias.local_solve solves the field again on the box of
the voxels whose mask changes plus R (docs/preview-radius.md), with the
voxels farther than R held; white_surf.remarch re-marches the mesh blocks
that the solved box touches. A group with no change of the mask changes
the overlay only. The working blocks are the re-marched blocks of the
working field (each with the revision that made it); the preview blocks
are those of the copy that differ. The page hides those blocks of the
overview mesh in the 3D view (level 0) and draws the shown blocks there,
and their plane cut on the slices, in a second colour.

The jobs run in one thread (Review.sjobs, baillarger.viewer.jobs.Jobs), on
the backend device (the GPU when there is one): the working field is in the
viewer's memory, so it cannot go to a worker process, and the solve of a
group is small (docs/formats/white-antialias.md). The newest request wins:
a request for another key stops the running job at its next group
(surface_preview.Stopped). Each group is atomic, so the state that a
stopped job leaves is valid, and the next job continues from it.

Grow. The grow brush (docs/plans/label-editing.md, Part 6). POST /review/grow
{strokes} (as /review/paint; no eraser) runs label_grow.grow as a job
(Review.gjobs) on echoes 2 and 3 (memory-mapped, read for the box only) and
the labels that the user sees (the dseg's labels with the pending edits, as
the slice tiles draw them). Its answer, polled with GET /review/grow?job=, is
the proposal: {voxels, labels, box, settings}. It writes nothing. The page
shows the proposal; an accepted proposal is a POST /review/paint of its
voxels, so it is one write and one undo. Without echoes 2 and 3 the route
refuses, and /review/queue says why (grow_off).

Grow log. Only with the viewer option --grow-log PATH (Review(grow_log=)),
the review appends one JSON object per line to that file (.jsonl, with a
sidecar of GROW_LOG_SPEC); without it, no grow log is written. It is a
debugging record of the grow brush, not an input of any step. Each line has
time (ISO 8601) and event:
- grow: job, strokes [{label, voxels}], settings; then proposal {voxels,
  labels}, box and seconds, or error.
- paint: strokes, grow_job (the accepted proposal's job, or null), voxels
  (the voxels that changed) and undo_depth.
- undo: voxels and undo_depth.
- surface: job, stroke_voxels, revision, kept and solves (their summaries),
  preview_blocks and seconds; or stopped, or error.

Paint only. With no queue and no log (sites and log None; the viewer
without --sites), the review has the paint routes only; the hemisphere comes
from the dseg's sidecar (wm-dseg/1).
"""

import argparse
import hashlib
import json
import multiprocessing
import os
import shlex
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from baillarger import blocks, label_edits, label_grow, white_dseg
from baillarger.bids import (
    Key,
    SidecarSpec,
    derivative_path,
    entities,
    file_sha256,
    provenance,
    sidecar_path,
    write_sidecar,
)
from baillarger.labels import CORTEX_LABEL, LUT_NAMES, WM_LABEL
from baillarger.viewer import surface_preview as SP
from baillarger.viewer.jobs import Jobs
from baillarger.wm_edits import EditLog, read_log
from baillarger.wm_sites import read_random_sites, read_sites, read_walls

type Arr = npt.NDArray[Any]
type Site = tuple[int, int, int]

#: the choice whose answer is the strokes of the paint mode
MANUAL = "manual-paint"
#: the eraser of the paint menu: the voxel takes its input label again
ERASER = "input"
#: the choice of an override site that writes its fix's labels into the edits
ACCEPT = "accept-fix"
#: the choice of a contact-handle site that writes its wall into the edits
APPLY = "apply-wall"
#: seconds a preview request waits before it answers as a job
WAIT_S = 1.5
#: the finished previews that the review keeps for polling (jobs.Jobs)
PREVIEWS_KEPT = 8

#: a file's identity (device, inode, mtime in ns), or None if it is not there
type Identity = tuple[int, int, int] | None


def identity(path: Path) -> Identity:
    """The identity of the file at path (os.stat), or None if there is none."""
    try:
        st = os.stat(path)
    except FileNotFoundError:
        return None
    return (st.st_dev, st.st_ino, st.st_mtime_ns)


def site_id(s: Sequence[int]) -> str:
    return f"{int(s[0])},{int(s[1])},{int(s[2])}"


#: the sidecar of the grow log (module docstring, Grow log)
GROW_LOG_SPEC = SidecarSpec(
    "grow-log/1",
    (
        Key("SpecVersion", "string", True, "format and version of the spec"),
        Key("Description", "string", True, "what the file is"),
        Key("Edits", "string", True, "the label edits of the review (path)"),
        Key("Hemisphere", "string", True, "R or L"),
        Key("Shape", "array of integers", True, "the grid's shape"),
        Key("Provenance", "object", True, "Created, Function, Version, Commit, Dirty"),
    ),
)


class GrowLog:
    """The grow log (module docstring, Grow log): append writes one line.
    The sidecar is written before the first line."""

    def __init__(self, path: Path, edits: Path, hemi: str, shape: Sequence[int]):
        self.path = path
        self._side = dict(
            SpecVersion=GROW_LOG_SPEC.version,
            Description="The grow brush's requests and the writes into the "
            "label edits of one review, one JSON object per line.",
            Edits=str(edits),
            Hemisphere=hemi,
            Shape=[int(n) for n in shape],
        )
        self._lock = threading.Lock()

    def append(self, event: str, **fields: Any) -> None:
        line = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), event=event, **fields)
        text = json.dumps(line, default=_json_default) + "\n"
        with self._lock:
            side = sidecar_path(self.path)
            if not side.exists():
                write_sidecar(
                    side,
                    GROW_LOG_SPEC,
                    dict(self._side, Provenance=provenance("review.GrowLog")),
                )
            with self.path.open("a") as fh:
                fh.write(text)


def _json_default(x: Any) -> Any:
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    raise TypeError(f"{type(x).__name__} is not JSON")


def _strokes_json(strokes: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        dict(label=st.get("label"), voxels=[[int(c) for c in v] for v in st["voxels"]])
        for st in strokes
    ]


def _size(r: dict[str, Any]) -> str | None:
    """The size of a contact site for the queue's list, or None."""
    if r["kind"] == "contact-handle":
        return f"{r['wall']} vox"
    if r["kind"] == "contact-piece":
        return f"{r['area_mm2']:.2f} mm²"
    if r["kind"] == "contact-border":
        return f"{r['length_mm']:.1f} mm"
    return None


def _names(beyond: str) -> list[str]:
    """The names of the labels of the column beyond (wm-sites/1)."""
    names = {**LUT_NAMES, 0: "outside"}
    return [names.get(int(x), x) for x in beyond.split(",")]


def parse_site(x: Any) -> Site:
    v = [int(c) for c in (x.split(",") if isinstance(x, str) else x)]
    if len(v) != 3:
        raise ValueError(f"a site is 3 integers, not {x!r}")
    return (v[0], v[1], v[2])


def random_count(n_ranked: int, share: float) -> int:
    """The number of random sites for a share of the session (module
    docstring)."""
    if not 0 <= share <= 1:
        raise ValueError(f"the random share must be from 0 to 1, not {share}")
    if share == 1:
        return n_ranked
    return int(round(n_ranked * share / (1 - share)))


def session_order(
    ranked: list[dict[str, Any]], random: list[dict[str, Any]], seed: int | None
) -> list[dict[str, Any]]:
    """The ranked rows in their order with the random rows at positions drawn
    with the seed."""
    n = len(ranked) + len(random)
    if not random:
        return list(ranked)
    pos = set(np.random.default_rng(seed).permutation(n)[: len(random)].tolist())
    rr, kk = iter(random), iter(ranked)
    return [next(rr) if i in pos else next(kk) for i in range(n)]


def classes(hemi: str) -> list[dict[str, Any]]:
    """The classes of a scribble: the labels of the set for the hemisphere
    (label-set/1), WM and cortex first (keys "wm", "cortex"), then outside."""
    wm, cx = WM_LABEL[hemi], CORTEX_LABEL[hemi]
    other = "Left-" if hemi == "R" else "Right-"
    rest = sorted(
        v
        for v, n in LUT_NAMES.items()
        if v not in (wm, cx, 0) and not n.startswith(other)
    )
    out = [dict(value=wm, name=LUT_NAMES[wm], key="wm")]
    out.append(dict(value=cx, name=LUT_NAMES[cx], key="cortex"))
    out += [dict(value=v, name=LUT_NAMES[v], key="") for v in rest]
    out.append(dict(value=0, name=LUT_NAMES[0], key="outside"))
    return out


def menu(hemi: str) -> list[dict[str, Any]]:
    """The labels of the paint mode: outside, WM and cortex of the hemisphere
    (label-set/1), and the eraser (value "input")."""
    wm, cx = WM_LABEL[hemi], CORTEX_LABEL[hemi]
    return [
        dict(value=0, name="outside", key="outside"),
        dict(value=wm, name=LUT_NAMES[wm], key="wm"),
        dict(value=cx, name=LUT_NAMES[cx], key="cortex"),
        dict(value=ERASER, name="input label (eraser)", key="input"),
    ]


def stroke_voxels(
    strokes: Sequence[dict[str, Any]], key: str
) -> list[tuple[Any, npt.NDArray[np.int64]]]:
    """Strokes, each {key: its label, voxels: [[i, j, k], ...]}, as (label,
    voxels (N, 3)) in stroke order. A voxel in two strokes stays in the later
    one only; a stroke left with no voxel is dropped. The labels are not
    checked here."""
    owner: dict[Site, int] = {}
    for k, st in enumerate(strokes):
        for v in st["voxels"]:
            owner[parse_site(v)] = k
    by: dict[int, list[Site]] = {}
    for v, k in owner.items():
        by.setdefault(k, []).append(v)
    return [
        (strokes[k][key], np.asarray(by[k], np.int64).reshape(-1, 3))
        for k in sorted(by)
    ]


# ------------------------------------------------------------------ the choices


@dataclass(frozen=True)
class Answer:
    """A choice's voxels on the grid and their new labels."""

    voxels: npt.NDArray[np.int64]
    labels: npt.NDArray[np.int64]
    params: dict[str, Any]


@dataclass(frozen=True)
class Preview:
    """A choice's preview on the grid: the voxels the answer changes, the voxels
    the correction then changes, whether the correction overrides the answer,
    and whether a face of the preview's box has WM on it (then the preview is
    approximate). correction_labels: the label that the correction gives each
    voxel of correction (None: not given; the surface preview needs them)."""

    answer: npt.NDArray[np.int64]
    correction: npt.NDArray[np.int64]
    overrides: bool
    cut_by_box: bool = False
    correction_labels: npt.NDArray[np.int64] | None = None


class Choices(Protocol):
    """Phase 1.3's choices at a site: labels is a box of the grid round the
    site (lo: its first voxel on the grid), half(params) voxels each way."""

    def half(self, params: dict[str, Any]) -> int: ...

    def answer(
        self, labels: Arr, lo: Site, site: Site, choice: str, params: dict[str, Any]
    ) -> Answer: ...

    def preview(
        self,
        labels: Arr,
        lo: Site,
        site: Site,
        choice: str,
        params: dict[str, Any],
        change: Answer | None = None,
    ) -> Preview: ...


class WmChoices:
    """Choices through baillarger.wm_choices (phase 1.3): run for the answer,
    preview for the preview. Both get a box of the grid, not the whole grid
    (wm_choices.preview copies the labels it is given). The box is one voxel
    larger each way than the box that preview reads (support(radius, reach)
    and the halo), so preview's cut_by_box sees the faces of its own box.
    The preview of manual-paint takes its voxels as a change (grid voxels,
    inside the box), given to preview as a wm_choices.Change. correct False:
    the previews have no correction (module docstring, No correction)."""

    def __init__(
        self,
        hemi: str,
        voxel_mm: npt.ArrayLike,
        halo_mm: float = 1.0,
        correct: bool = True,
    ) -> None:
        self.correct = bool(correct)
        self.hemi = hemi
        self.voxel_mm = np.asarray(voxel_mm, np.float64)
        self.halo_mm = float(halo_mm)

    def half(self, params: dict[str, Any]) -> int:
        from baillarger import wm_choices as wc

        halo = int(np.ceil(self.halo_mm / self.voxel_mm - 1e-9).max())
        return wc.support(int(params.get("radius", 1)), int(params.get("reach", 4))) + (
            halo + 1
        )

    def answer(
        self, labels: Arr, lo: Site, site: Site, choice: str, params: dict[str, Any]
    ) -> Answer:
        from baillarger import wm_choices as wc

        local = _local(site, lo)
        ch = wc.run(choice, labels, local, self.hemi, **params)
        v = np.asarray(ch.voxels, np.int64).reshape(-1, 3) + np.asarray(lo)
        return Answer(v, np.asarray(ch.labels, np.int64).ravel(), dict(ch.params))

    def preview(
        self,
        labels: Arr,
        lo: Site,
        site: Site,
        choice: str,
        params: dict[str, Any],
        change: Answer | None = None,
    ) -> Preview:
        from baillarger import wm_choices as wc

        off = np.asarray(lo)
        what: str | wc.Change = choice
        if change is not None:
            what = wc.Change(
                np.asarray(change.voxels, np.int64).reshape(-1, 3) - off,
                np.asarray(change.labels, np.int64).ravel(),
            )
        p = wc.preview(
            labels,
            _local(site, lo),
            self.hemi,
            what,
            voxel_mm=self.voxel_mm,
            halo_mm=self.halo_mm,
            correct=self.correct,
            **params,
        )
        return Preview(
            np.asarray(p.answer.voxels, np.int64).reshape(-1, 3) + off,
            np.asarray(p.correction.voxels, np.int64).reshape(-1, 3) + off,
            bool(p.overrides),
            cut_by_box=bool(p.cut_by_box),
            correction_labels=np.asarray(p.correction.labels, np.int64).ravel(),
        )


def _local(site: Site, lo: Site) -> Site:
    return (site[0] - lo[0], site[1] - lo[1], site[2] - lo[2])


# ------------------------------------------------------------------ the worker


def _preview_worker(conn: Any) -> None:
    """The preview worker process: for each request (choices, box, lo, site,
    choice, params, change) on conn, ("ok", Preview) or ("error", message).
    Ends when the viewer's end of conn closes."""
    while True:
        try:
            choices, box, lo, site, choice, params, change = conn.recv()
        except EOFError:
            return
        try:
            out: tuple[str, Any] = (
                "ok",
                choices.preview(box, lo, site, choice, params, change),
            )
        except Exception as exc:  # reported to the viewer
            out = ("error", f"{type(exc).__name__}: {exc}")
        conn.send(out)


def _preview_dict(p: Preview, t0: float) -> dict[str, Any]:
    """A preview as the page gets it; t0: the time it started."""
    return dict(
        status="done",
        answer=p.answer.tolist(),
        correction=p.correction.tolist(),
        overrides=p.overrides,
        cut_by_box=p.cut_by_box,
        seconds=time.perf_counter() - t0,
    )


class PreviewError(Exception):
    """A preview that the worker did not give: it failed, it was replaced by a
    newer preview, or the worker ended without a result."""


@dataclass
class _Worker:
    proc: Any  # multiprocessing.context.SpawnProcess
    conn: Any  # multiprocessing.connection.Connection
    #: stopped by a newer preview (Review._stop_worker)
    replaced: bool = False


# ------------------------------------------------------------------ regenerate

#: the regenerate command, without its arguments
REGENERATE = (sys.executable, "-m", "baillarger.regenerate")


# ------------------------------------------------------------------ the review


class Review:
    """The review on the server: the queue, the answer log at log, the label
    edits at edits (label-edits/1, made at the first answer or paint
    that changes a label), the session, the choices and the undo stack of the
    paints (module docstring). labels() gives the segmentation's voxels (the
    whole grid, read once: the label pyramid's level 0); random(n, seed) the
    random sites (wm_sites.read_random_sites); inputs the input labels
    (default: white_dseg.input_labels(dseg)). regenerate: the regenerate
    command without its arguments (module docstring, Regenerate). With sites
    and log None, the review is paint only (module docstring). editing: on
    at start (module docstring, Editing). grow_log: the grow log's file, or
    None for no grow log (module docstring, Grow log). Raises
    ValueError if the edits are on another grid or of the other hemisphere,
    or if only one of sites and log is given."""

    def __init__(
        self,
        sites: Path | None,
        log: Path | None,
        edits: Path,
        dseg: Path,
        labels: Callable[[], Arr],
        affine: npt.ArrayLike,
        random: Callable[[int, int], list[dict[str, Any]]] | None,
        choices: Choices | None = None,
        inputs: Path | None = None,
        regenerate: Sequence[str] = REGENERATE,
        surface: Path | None = None,
        device: str | None = None,
        echoes: Sequence[Path] | None = None,
        editing: bool = True,
        grow_log: Path | None = None,
    ) -> None:
        import nibabel as nib

        if (sites is None) != (log is None):
            raise ValueError("a queue needs both its sites and its log")
        self.dseg_sha = file_sha256(dseg)
        #: the outputs that the review reads, and their identities at start
        #: (_check_outputs)
        outs = white_dseg.output_paths(Path(dseg))
        #: the dseg's copy of the edits that it used (_dseg_edits)
        self._copy_path = outs["edits"]
        self._copy: label_edits.Edits | None = None
        self._outputs: dict[Path, Identity] = {
            Path(p): identity(Path(p)) for p in (dseg, outs["diff"], outs["edits"])
        }
        if sites is not None:
            self._outputs[Path(sites)] = identity(Path(sites))
        #: the white surface and its antialiased field (module docstring,
        #: Surface preview); the field is an output that regenerate replaces
        self.surface = None if surface is None else Path(surface)
        self.field_path: Path | None = None
        if self.surface is not None:
            from baillarger.white_surf import field_path

            try:
                self.field_path = field_path(self.surface)
            except ValueError:  # not a BIDS name: no field, the preview refuses
                self.field_path = None
            if self.field_path is not None:
                self._outputs[self.field_path] = identity(self.field_path)
        self.device = device
        self.rows: list[dict[str, Any]] = []
        #: the walls of the contact-handle sites (module docstring, apply-wall)
        self._walls: Arr = np.zeros(0)
        self.log_path: Path | None = None
        self._log: EditLog | None = None
        if sites is not None and log is not None:
            self.rows, self.side = read_sites(sites)
            self.hemi = str(self.side["Hemisphere"])
            self._walls = read_walls(Path(sites))
            if "WallsFile" in self.side:
                wp = Path(sites).with_name(self.side["WallsFile"])
                self._outputs[wp] = identity(wp)
            self.queue_sha = file_sha256(sites)
            self.log_path = Path(log)
            if not self.log_path.exists():
                EditLog.create(self.log_path, dseg, self.hemi)
            self._log = EditLog(self.log_path)
        else:
            self.hemi = str(white_dseg.dseg_sidecar(Path(dseg))["Hemisphere"])
        #: whether the topology correction made the dseg (module docstring, No
        #: correction); a dseg with no sidecar is taken as corrected
        self.corrected = True
        if sidecar_path(Path(dseg)).exists():
            side = white_dseg.dseg_sidecar(Path(dseg))
            self.corrected = bool(side.get("Corrected", True))
        self.labels, self.random = labels, random
        self.affine = np.asarray(affine, np.float64)
        self.shape = tuple(int(n) for n in nib.nifti1.load(dseg).shape[:3])
        if self._log is not None and tuple(self._log.read().shape) != self.shape:
            raise ValueError(f"{self.log_path}: the log is not on the dseg's grid")
        self.edits = Path(edits)
        #: the edits as this review last read or wrote them (the memory copy
        #: of label_edits.update)
        self._cur: label_edits.Current | None = None
        if label_edits.edits_paths(self.edits)["sidecar"].exists():
            self._read_edits()
        self.inputs = Path(inputs) if inputs is not None else None
        #: the input labels, opened once (_input_labels): the memory-mapped
        #: grid, and its source, kept while the review runs (a temporary
        #: decompressed copy is removed when the source is collected)
        self._inputs_map: Arr | None = None
        self._inputs_src: blocks.NiftiSource | None = None
        self._fix_rows: Arr | None = None
        voxel_mm = np.linalg.norm(self.affine[:3, :3], axis=0)
        self.choices: Choices = choices or WmChoices(
            self.hemi, voxel_mm, correct=self.corrected
        )
        self.dseg = Path(dseg)
        self.lock = threading.Lock()  # every write, and the session
        self.session: int | None = None
        self.share: float | None = None
        self.seed: int | None = None
        self.order: list[dict[str, Any]] = []
        #: the previews of the choices (module docstring)
        self.jobs: Jobs[dict[str, Any]] = Jobs(
            log=lambda m: None, keep_in_memory=PREVIEWS_KEPT
        )
        #: the preview worker process, started at the first slow preview
        self._worker: _Worker | None = None
        self._wlock = threading.Lock()  # self._worker
        self._plock = threading.Lock()  # a preview request's stop and start
        #: the number of stops: a job started before a stop does not start
        #: a worker after it
        self._stops = 0
        #: the undo stack: the earlier entries of each write into the edits,
        #: and the SHA-256 of the edits that the write left
        self.undo: list[label_edits.Edits] = []
        self._undo_sha: list[str] = []
        #: the surface previews (module docstring, Surface preview): their
        #: jobs, the working state (made by the first job), and the number of
        #: stops (a job stops at its next group when it changes)
        self.sjobs: Jobs[dict[str, Any]] = Jobs(
            log=lambda m: None, keep_in_memory=PREVIEWS_KEPT
        )
        self._sp: SP.SurfacePreview | None = None
        self._sstops = 0
        self._splock = threading.Lock()  # a surface preview request's stop and start
        #: the grow brush (module docstring, Grow): echoes 2 and 3, opened at
        #: the first grow, and its jobs
        self.echo_paths = None if echoes is None else [Path(e) for e in echoes]
        self._echo_maps: list[Arr] | None = None
        self._echo_srcs: list[Any] = []
        self.gjobs: Jobs[dict[str, Any]] = Jobs(
            log=lambda m: None, keep_in_memory=PREVIEWS_KEPT
        )
        #: the grow log (module docstring, Grow log), only with its file
        self.grow_log: GrowLog | None = None
        if grow_log is not None:
            self.grow_log = GrowLog(Path(grow_log), self.edits, self.hemi, self.shape)
        #: the regenerate command without its arguments (module docstring,
        #: Regenerate)
        self.regenerate_command = list(regenerate)
        #: the writes into the edits are allowed (module docstring, Editing)
        self.editing = bool(editing)
        last = self._log.sessions() if self._log is not None else []
        if last:
            self._resume(last[-1])

    @property
    def paint_only(self) -> bool:
        return self._log is None

    @property
    def log(self) -> EditLog:
        """The answer log. Raises ValueError for a review that is paint only."""
        if self._log is None:
            raise ValueError(
                "paint only: the viewer runs without --sites (no queue, no log)"
            )
        return self._log

    # -------------------------------------------------------------- sessions
    def _ranked(self) -> list[dict[str, Any]]:
        return [dict(r, how="ranked") for r in self.rows]

    def _draw(self, share: float, seed: int | None) -> list[dict[str, Any]]:
        n = random_count(len(self.rows), share)
        assert self.random is not None
        rnd = (
            [dict(r, how="random", rank=None) for r in self.random(n, seed or 0)]
            if n
            else []
        )
        ranked = [] if share == 1 else self._ranked()
        return session_order(ranked, rnd, seed)

    def _resume(self, rec: dict[str, Any]) -> None:
        self.session = int(rec["Session"])
        self.share, self.seed = float(rec["RandomShare"]), rec["RandomSeed"]
        self.order = self._draw(self.share, self.seed)

    def start(self, share: float, seed: int | None) -> dict[str, Any]:
        """A new session (module docstring)."""
        _ = self.log  # refused when paint only
        share = float(share)
        random_count(len(self.rows), share)  # checks the share
        if share > 0 and seed is None:
            raise ValueError("a seed is needed when the random share is above 0")
        with self.lock:
            order = self._draw(share, seed)
            sid = self.log.start_session(
                share,
                None if share == 0 else int(seed or 0),
                self.dseg_sha,
                self.queue_sha,
            )
            self.session, self.share, self.seed, self.order = sid, share, seed, order
        return self._info()

    def resume(self) -> dict[str, Any]:
        last = self.log.sessions()
        if not last:
            raise ValueError("no session in the log to resume")
        with self.lock:
            self._resume(last[-1])
        return self._info()

    def _info(self) -> dict[str, Any]:
        out = self.session_info()
        assert out is not None
        return out

    def session_info(self) -> dict[str, Any] | None:
        if self.session is None:
            return None
        return dict(
            id=self.session,
            random_share=self.share,
            seed=self.seed,
            n_random=sum(r["how"] == "random" for r in self.order),
            n_ranked=sum(r["how"] == "ranked" for r in self.order),
        )

    def _need(self) -> int:
        _ = self.log  # refused when paint only
        if self.session is None:
            raise ValueError("start a session first")
        return self.session

    # -------------------------------------------------------------- states
    def states(self) -> dict[Site, str]:
        """The state of each site of the session (module docstring)."""
        if self.session is None:
            return {}
        log = self.log.read()
        s = self.session
        out: dict[Site, str] = {}
        for r in log.shown(s):
            out[parse_site(r["Site"])] = "shown"
        for r in log.records:
            if r["Record"] == "skipped" and r["Session"] == s:
                out[parse_site(r["Site"])] = "skipped"
        for site in log.answered(s):
            out[parse_site(site)] = "answered"
        return out

    def _row(self, r: dict[str, Any], state: str) -> dict[str, Any]:
        rnd = r["how"] == "random"
        hide = rnd and state != "answered"
        return dict(
            id=site_id((r["i"], r["j"], r["k"])),
            kind=None if hide else r["kind"],
            rank=None if rnd else r["rank"],
            score=r.get("score"),
            size=None if rnd else _size(r),
            excised=None if hide else r.get("excised"),
            state=state,
        )

    def queue(self) -> dict[str, Any]:
        st = self.states()
        cmd: str | None = None
        off: str | None = None
        try:
            cmd = shlex.join(self.regenerate_argv())
        except ValueError as exc:
            off = str(exc)
        rows = self.order if self.session is not None else self._ranked()
        return dict(
            sites=[
                self._row(r, st.get((r["i"], r["j"], r["k"]), "not shown"))
                for r in rows
            ],
            session=self.session_info(),
            classes=classes(self.hemi),
            menu=menu(self.hemi),
            affine=self.affine.tolist(),
            log=None if self.log_path is None else str(self.log_path),
            edits=str(self.edits),
            editing=self.editing,
            regenerate_command=cmd,
            regenerate_off=off,
            outputs_changed=self._changed_outputs(),
            hemisphere=self.hemi,
            corrected=self.corrected,
            paint_only=self.paint_only,
            undo_depth=len(self.undo),
            grow=self.grow_off() is None,
            grow_off=self.grow_off(),
        )

    def _find(self, site: Site) -> dict[str, Any]:
        for r in self.order:
            if (r["i"], r["j"], r["k"]) == site:
                return r
        raise ValueError(f"site {site_id(site)} is not in the session")

    def next(self, site: str | None = None) -> dict[str, Any]:
        """The next site not shown, or the site named; recorded as shown."""
        s = self._need()
        with self.lock:
            if site is None:
                st = self.states()
                todo = [r for r in self.order if (r["i"], r["j"], r["k"]) not in st]
                if not todo:
                    return dict(site=None)
                r = todo[0]
            else:
                r = self._find(parse_site(site))
            c = (r["i"], r["j"], r["k"])
            self.log.shown(s, c, r["kind"], r["rank"], r.get("score"))
        mm = (self.affine @ np.r_[np.asarray(c, float), 1.0])[:3]
        rnd = r["how"] == "random"
        handle = not rnd and r["kind"] == "contact-handle"
        beyond = None if rnd else r.get("beyond")
        return dict(
            site=dict(
                id=site_id(c),
                kind=None if rnd else r["kind"],
                rank=None if rnd else r["rank"],
                voxel=list(c),
                mm=[float(x) for x in mm],
                proposal=None if rnd else r.get("proposal"),
                move=r["move"] if handle else None,
                wall=self._wall_voxels(r).tolist() if handle else None,
                length_mm=None if rnd else r.get("length_mm"),
                area_mm2=None if rnd else r.get("area_mm2"),
                beyond=None if not beyond else _names(beyond),
                excised=None if rnd else r.get("excised"),
            )
        )

    def skip(self, site: str) -> dict[str, Any]:
        s = self._need()
        c = parse_site(site)
        self._find(c)
        with self.lock:
            self.log.skipped(s, c)
        return dict(site=site_id(c), state="skipped")

    # -------------------------------------------------------------- edits
    def _read_edits(self) -> label_edits.Edits:
        """The current edits (empty if there is no file yet), checked against
        the review's grid, affine and hemisphere (label_edits.read)."""
        if not label_edits.edits_paths(self.edits)["sidecar"].exists():
            return label_edits.empty()
        return label_edits.read(
            self.edits, shape=self.shape, affine=self.affine, hemisphere=self.hemi
        )

    def _changed_outputs(self) -> list[str]:
        """The names of the dseg, the queue, the fix diff and the dseg's copy
        of the edits that are not the files that the review read at start."""
        return [p.name for p, i in self._outputs.items() if identity(p) != i]

    def _check_outputs(self) -> None:
        """Raises ValueError if the dseg, the queue, the fix diff or the dseg's
        copy of the edits is not the file that the review read at start
        (module docstring, Outputs replaced)."""
        changed = self._changed_outputs()
        if changed:
            raise ValueError(
                f"the outputs were regenerated while the viewer ran "
                f"({', '.join(changed)} changed): restart the viewer; "
                f"nothing was written"
            )

    def _need_editing(self) -> None:
        """Raises ValueError if editing is off (module docstring, Editing)."""
        if not self.editing:
            raise ValueError(
                f"editing is off: switch it on in the pane to write into "
                f"{self.edits}; nothing was written"
            )

    def set_editing(self, on: bool) -> dict[str, Any]:
        """Editing on or off for this viewer run (module docstring, Editing):
        {editing, edits}. Raises ValueError, and leaves editing off, if it is
        to go on and the dseg has no copy of the edits that it can read."""
        with self.lock:
            if on:
                try:
                    self._dseg_edits()
                except (ValueError, OSError) as exc:
                    raise ValueError(
                        f"editing stays off: the dseg has no copy of the edits that "
                        f"the viewer can read ({exc}); the output set needs a "
                        f"regeneration (regenerate_command), then a restart of the "
                        f"viewer"
                    ) from exc
            self.editing = bool(on)
            return dict(editing=self.editing, edits=str(self.edits))

    def _update(
        self,
        fn: Callable[[label_edits.Current], label_edits.Edits | None],
        after: Callable[[label_edits.Current], None] | None = None,
    ) -> label_edits.Current:
        """One locked read-change-write of the edits (label_edits.update),
        with the memory copy. The labels that fn writes are checked
        (label_edits.paint, label_edits.restore). First, under the edits'
        file lock, refuse if the outputs were replaced (_check_outputs).
        after: the step after the write, under the same file lock (if it
        raises, the edits are written back; label_edits.update). Refused,
        before the edits' file or lock is touched, while editing is off
        (module docstring, Editing). Call with the lock held."""
        self._need_editing()

        def checked(cur: label_edits.Current) -> label_edits.Edits | None:
            self._check_outputs()
            return fn(cur)

        self._cur = label_edits.update(
            self.edits,
            checked,
            hemisphere=self.hemi,
            shape=self.shape,
            affine=self.affine,
            known=self._cur,
            labels_checked=True,
            after=after,
        )
        return self._cur

    def _input_labels(self) -> Arr:
        """The input labels of the whole grid, memory-mapped: opened once for
        the review (blocks.open_volume decompresses a .nii.gz once), so that a
        read of voxels by index reads only those voxels. Raises ValueError if
        they are not on the review's grid or have a scaling."""
        if self._inputs_map is None:
            if self.inputs is None:
                self.inputs = white_dseg.input_labels(self.dseg)
            src = blocks.open_volume(self.inputs)
            if tuple(src.shape[:3]) != self.shape:
                raise ValueError(
                    f"{self.inputs.name}: the input labels are not on the grid "
                    f"{self.shape}"
                )
            from nibabel.arrayproxy import ArrayProxy

            proxy = src.img.dataobj
            if not isinstance(proxy, ArrayProxy) or (proxy.slope, proxy.inter) != (
                1.0,
                0.0,
            ):
                raise ValueError(f"{self.inputs.name}: the input labels are scaled")
            m = np.asarray(proxy.get_unscaled())
            self._inputs_map = m.reshape(m.shape[:3])
            self._inputs_src = src
        return self._inputs_map

    def _painted(
        self, edits: label_edits.Edits, voxels: Arr, labels: Arr
    ) -> tuple[label_edits.Edits, label_edits.Edits, Arr]:
        """The edits with the voxels painted with the labels (label_edits.paint,
        against the dseg's labels from labels() and the dseg's copy of the
        edits that it used; label_edits.INPUT for the eraser), the undo: the
        earlier entries of the voxels whose label changes, and the input
        labels of the voxels (int64). Only the voxels are read, not their
        box. Raises ValueError for a voxel off the grid or a label not in
        label-set/1."""
        v = np.asarray(voxels, np.int64).reshape(-1, 3)
        if not len(v):
            return edits, label_edits.empty(), np.zeros(0, np.int64)
        grid = self._input_labels()
        # the whole grids, unread: paint indexes only the voxels (the input
        # labels are a memory map, the dseg's labels are in memory). paint
        # refuses a voxel off the grid before the input labels are indexed.
        new, undo = label_edits.paint(
            edits,
            grid,
            v,
            np.asarray(labels, np.int64),
            dseg=self.labels(),
            shape=self.shape,
            dseg_edits=self._dseg_edits_or_none(),
        )
        return new, undo, grid[tuple(v.T)].astype(np.int64)

    def _dseg_edits_or_none(self) -> label_edits.Edits | None:
        """The dseg's copy of the edits that it used (_dseg_edits), or None
        if the dseg has none."""
        try:
            return self._dseg_edits()
        except ValueError:
            return None

    def _on_grid(self, v: Arr) -> None:
        if len(v) and not np.all((v >= 0) & (v < self.shape)):
            raise ValueError("a voxel is outside the grid")

    def _commit(
        self,
        voxels: Arr,
        labels: Arr,
        after: Callable[[Arr], None] | None = None,
    ) -> tuple[label_edits.Edits, Arr]:
        """Under the lock: the voxels painted with the labels in one locked
        read-change-write of the edits (_painted, _update), and their earlier
        entries pushed on the undo stack. after, if given, is called with the
        input labels of the voxels after the write, under the edits' file
        lock; if it raises, the edits are written back, nothing is pushed,
        and its error propagates. Returns the undo (no voxel: nothing is
        written or pushed) and the input labels of the voxels."""
        out: dict[str, Any] = {}

        def fn(cur: label_edits.Current) -> label_edits.Edits | None:
            new, undo, inp = self._painted(cur.edits, voxels, labels)
            out.update(undo=undo, inp=inp)
            return new if len(undo) else None

        def step(cur: label_edits.Current) -> None:
            assert after is not None
            after(out["inp"])

        cur = self._update(fn, None if after is None else step)
        undo: label_edits.Edits = out["undo"]
        if len(undo):
            assert cur.sha is not None
            self.undo.append(undo)
            self._undo_sha.append(cur.sha)
        return undo, out["inp"]

    def _pop_undo(self) -> int:
        """Under the lock: the top of the undo stack written back
        (label_edits.restore) and popped. Returns its number of voxels.
        Raises ValueError, and changes nothing, if the edits on disk are not
        the ones that the top write left, or if the outputs were replaced
        (_update)."""
        u, sha = self.undo[-1], self._undo_sha[-1]

        def fn(cur: label_edits.Current) -> label_edits.Edits:
            if cur.sha != sha:
                raise ValueError(
                    "the edits on disk are not the ones that this viewer run last "
                    "wrote (another writer changed them): undo refused"
                )
            return label_edits.restore(cur.edits, u)

        self._update(fn)
        self.undo.pop()
        self._undo_sha.pop()
        return len(u)

    # -------------------------------------------------------------- paint
    def paint_voxels(self, strokes: Sequence[dict[str, Any]]) -> tuple[Arr, Arr]:
        """The strokes of a paint (module docstring) as voxels (N, 3) and their
        labels (label_edits.INPUT for the eraser), a voxel in two strokes in
        the later one only (stroke_voxels). Raises ValueError for no stroke, a
        label not in the menu or a voxel off the grid."""
        if not strokes:
            raise ValueError("a paint needs at least one stroke")
        allowed = {m["value"] for m in menu(self.hemi)}
        vs, labs = [], []
        for lab, v in stroke_voxels(strokes, "label"):
            if isinstance(lab, bool) or lab not in allowed:
                raise ValueError(
                    f"the label {lab!r} is not in the paint menu "
                    f"{sorted(allowed, key=str)}"
                )
            self._on_grid(v)
            vs.append(v)
            labs.append(
                np.full(len(v), label_edits.INPUT if lab == ERASER else int(lab))
            )
        if not vs:
            raise ValueError("a paint needs at least one voxel")
        return np.concatenate(vs).astype(np.int64), np.concatenate(labs).astype(
            np.int64
        )

    def paint(
        self, strokes: Sequence[dict[str, Any]], grow_job: str | None = None
    ) -> dict[str, Any]:
        """A paint (module docstring): {voxels, undo_depth}. grow_job: the
        job of the grow proposal that the strokes accept (the grow log)."""
        self._need_editing()
        v, lab = self.paint_voxels(strokes)
        with self.lock:
            undo, _ = self._commit(v, lab)
            out = dict(voxels=len(undo), undo_depth=len(self.undo))
        if self.grow_log is not None:
            self.grow_log.append(
                "paint", strokes=_strokes_json(strokes), grow_job=grow_job, **out
            )
        return out

    # -------------------------------------------------------------- grow
    def grow_off(self) -> str | None:
        """Why the grow brush is off (no echoes 2 and 3), or None."""
        if self.echo_paths is None or len(self.echo_paths) != 2:
            return "the grow brush needs echoes 2 and 3 (--echo-dir)"
        missing = [p.name for p in self.echo_paths if not p.is_file()]
        if missing:
            return f"the grow brush needs echoes 2 and 3: {', '.join(missing)} missing"
        return None

    def _echoes(self) -> list[Arr]:
        """Echoes 2 and 3 of the whole grid, memory-mapped, opened once
        (blocks.open_volume, as _input_labels). Raises ValueError if they are
        not on the review's grid."""
        if self._echo_maps is None:
            assert self.echo_paths is not None
            maps, srcs = [], []
            for p in self.echo_paths:
                src = blocks.open_volume(p)
                if tuple(src.shape[:3]) != self.shape:
                    raise ValueError(
                        f"{p.name}: the echo is not on the grid {self.shape}"
                    )
                m = np.asarray(src.img.dataobj)
                maps.append(m.reshape(m.shape[:3]))
                srcs.append(src)
            self._echo_maps, self._echo_srcs = maps, srcs
        return self._echo_maps

    def _current_box(self, pending: tuple[Arr, Arr], box: label_grow.Box) -> Arr:
        """The labels that the user sees in a box: the dseg's labels with the
        pending edits (_pending: the voxels and their labels) written in."""
        (a0, b0, c0), (a1, b1, c1) = box
        crop = np.array(self.labels()[a0:a1, b0:b1, c0:c1])
        v, lab = pending
        q = v - np.asarray(box[0], np.int64)
        ok = np.all((q >= 0) & (q < np.asarray(crop.shape)), axis=1)
        crop[tuple(q[ok].T)] = lab[ok]
        return crop

    def grow(self, strokes: Sequence[dict[str, Any]]) -> dict[str, Any]:
        """The grow brush's proposal of the strokes (module docstring, Grow),
        or a job that computes it: {status, job}, and when done {voxels,
        labels, box, settings}. It writes nothing. Raises ValueError as a
        paint does for the strokes, for the eraser, if the grow brush is off,
        and if the outputs were replaced."""
        off = self.grow_off()
        if off is not None:
            raise ValueError(off)
        if any(st.get("label") == ERASER for st in strokes):
            raise ValueError("the eraser is not in grow mode")
        self.paint_voxels(strokes)  # the labels and the grid, checked
        seeds = [(int(lab), v) for lab, v in stroke_voxels(strokes, "label")]
        with self.lock:
            self._check_outputs()
            edits = self._read_edits()
            pending = self._pending(edits)
        h = hashlib.sha256()
        for lab, v in seeds:
            h.update(str(lab).encode())
            h.update(np.ascontiguousarray(v).tobytes())
            h.update(b"|")
        for a in (edits.index, edits.label):
            h.update(np.ascontiguousarray(a).tobytes())
        key = h.hexdigest()[:24]
        wm = WM_LABEL[self.hemi]
        paint = [m["value"] for m in menu(self.hemi) if m["value"] != ERASER]

        def work(log: Any) -> dict[str, Any]:
            t0 = time.perf_counter()
            e2, e3 = self._echoes()

            def echoes(b: label_grow.Box) -> tuple[Arr, Arr]:
                sl = tuple(slice(x, y) for x, y in zip(b[0], b[1], strict=True))
                return np.asarray(e2[sl]), np.asarray(e3[sl])

            try:
                p = label_grow.grow(
                    seeds,
                    lambda b: self._current_box(pending, b),
                    echoes,
                    shape=self.shape,
                    wm=wm,
                    paint=paint,
                )
            except Exception as e:
                if self.grow_log is not None:
                    self.grow_log.append(
                        "grow", job=key, strokes=_strokes_json(strokes), error=str(e)
                    )
                raise
            if self.grow_log is not None:
                self.grow_log.append(
                    "grow",
                    job=key,
                    strokes=_strokes_json(strokes),
                    settings=p.settings.as_dict(),
                    proposal=dict(voxels=p.voxels(self.shape), labels=p.label),
                    box=[list(p.box[0]), list(p.box[1])],
                    seconds=time.perf_counter() - t0,
                )
            return dict(
                voxels=p.voxels(self.shape).tolist(),
                labels=p.label.tolist(),
                box=[list(p.box[0]), list(p.box[1])],
                settings=p.settings.as_dict(),
                seconds=time.perf_counter() - t0,
            )

        out = self.gjobs.run(key, "grow", work)
        if out["status"] == "error":
            return dict(status="failed", job=key, error=out["error"])
        return self._goutcome(key, self.gjobs.wait(key, WAIT_S))

    def _goutcome(self, key: str, out: dict[str, Any]) -> dict[str, Any]:
        if out["status"] == "error":
            return dict(status="failed", job=key, error=out["error"])
        if out["status"] == "running":
            return dict(status="running", job=key)
        if out["status"] != "done":
            raise ValueError(f"no grow job {key}")
        try:
            r = self.gjobs.get(key)
        except KeyError:
            raise ValueError(f"no grow job {key}") from None
        return dict(status="done", job=key, **r)

    def grow_job(self, key: str) -> dict[str, Any]:
        """The state of the grow job key (_goutcome)."""
        return self._goutcome(key, self.gjobs.wait(key, 0))

    def undo_last(self) -> dict[str, Any]:
        """The last write into the edits undone (module docstring, Undo): its
        earlier entries written back (label_edits.restore). {voxels,
        undo_depth}. Raises ValueError if the stack is empty, or if another
        writer changed the edits since the top write (_pop_undo)."""
        self._need_editing()
        with self.lock:
            if not self.undo:
                raise ValueError("nothing to undo in this viewer run")
            n = self._pop_undo()
            out = dict(voxels=n, undo_depth=len(self.undo))
        if self.grow_log is not None:
            self.grow_log.append("undo", **out)
        return out

    def _fix(self, site: Site) -> tuple[int, Arr, Arr]:
        """The fix of the override site: its id, its voxels (N, 3, sorted by
        linear index) and their labels (fix_diff.fix_voxels on the dseg's fix
        diff). Raises ValueError for a site that is not an override site."""
        from baillarger import fix_diff

        r = self._find(site)
        if r["kind"] != "override" or r["how"] != "ranked":
            raise ValueError(
                f"{ACCEPT}: the site {site_id(site)} is not an override site"
            )
        # the fix ids of the rows are those of the fix diff at start
        self._check_outputs()
        if self._fix_rows is None:
            rows = fix_diff.read_diff(
                white_dseg.output_paths(self.dseg)["diff"], self.shape
            )
            self._check_outputs()  # not replaced during the read
            self._fix_rows = rows
        fid = int(r["fix"])
        idx, new = fix_diff.fix_voxels(self._fix_rows, fid)
        if not len(idx):
            raise ValueError(f"{ACCEPT}: fix {fid} has no voxel in the fix diff")
        v = np.stack(np.unravel_index(idx, self.shape), 1).astype(np.int64)
        return fid, v, new

    def _wall_voxels(self, r: dict[str, Any]) -> Arr:
        """The voxels (N, 3) of the wall of a contact-handle site's row."""
        w = self._walls
        idx = w["index"][w["site"] == r["rank"]] if len(w) else np.zeros(0, np.int64)
        v = np.stack(np.unravel_index(np.sort(idx), self.shape), 1)
        return v.astype(np.int64)

    def _wall(self, site: Site) -> tuple[str, Arr, Arr]:
        """The wall of the contact-handle site as an answer (module docstring,
        apply-wall): its move, its voxels (N, 3) and their labels. Raises
        ValueError for a site that is not a contact-handle site."""
        r = self._find(site)
        if r["kind"] != "contact-handle" or r["how"] != "ranked":
            raise ValueError(
                f"{APPLY}: the site {site_id(site)} is not a contact-handle site"
            )
        self._check_outputs()  # the walls are those of the labels at start
        v = self._wall_voxels(r)
        if not len(v):
            raise ValueError(f"{APPLY}: the site {site_id(site)} has no wall")
        if r["move"] == "fill":
            return "fill", v, np.full(len(v), WM_LABEL[self.hemi], np.int64)
        # a box that holds the nearest voxel outside the mask of each wall voxel:
        # one of them touches the wall, so none is farther than the diagonal
        vox = np.linalg.norm(self.affine[:3, :3], axis=0)
        ext = v.max(0) - v.min(0) + 2
        m = int(np.ceil(np.linalg.norm(ext * vox) / vox.min())) + 1
        lo = np.maximum(v.min(0) - m, 0)
        hi = np.minimum(v.max(0) + m + 1, self.shape)
        box = np.array(self.labels()[tuple(map(slice, lo, hi))], np.int64)
        at = tuple((v - lo).T)
        cut = np.zeros(box.shape, bool)
        cut[at] = True
        donor = ~np.isin(box, white_dseg.FILLED_LABELS[self.hemi]) & ~cut
        white_dseg.relabel_cuts(box, cut, donor, vox)
        return "cut", v, box[at]

    # -------------------------------------------------------------- pending
    def _dseg_edits(self) -> label_edits.Edits:
        """The dseg's copy of the edits that it used, read once (the outputs
        check sees a new copy). Raises ValueError if the dseg has none."""
        if self._copy is None:
            if not label_edits.edits_paths(self._copy_path)["sidecar"].exists():
                raise ValueError(
                    f"{self._copy_path.name}: the dseg has no copy of the edits "
                    f"that it used; regenerate the dseg"
                )
            self._copy = label_edits.read(
                self._copy_path,
                shape=self.shape,
                affine=self.affine,
                hemisphere=self.hemi,
            )
        return self._copy

    def pending(self) -> dict[str, Any]:
        """The pending edits (module docstring, Pending): {voxels, labels}, the
        voxels in linear-index order. Raises ValueError if the outputs were
        replaced or the dseg has no copy of the edits."""
        with self.lock:
            self._check_outputs()
            v, out = self._pending(self._read_edits())
        return dict(voxels=v.tolist(), labels=out.tolist())

    def _pending(self, edits: label_edits.Edits) -> tuple[Arr, Arr]:
        """The voxels (N, 3, in linear-index order) where edits and the dseg's
        copy of the edits differ (label_edits.differ), and the label of each
        in edits (int64; an erased voxel: its input label)."""
        idx, lab = label_edits.differ(edits, self._dseg_edits())
        v = np.stack(np.unravel_index(idx, self.shape), 1).astype(np.int64)
        out = lab.astype(np.int64)
        erased = out == label_edits.INPUT
        if erased.any():
            out[erased] = self._input_labels()[tuple(v[erased].T)]
        return v.reshape(-1, 3), out

    def _strokes_change(self, site: Site, strokes: Sequence[dict[str, Any]]) -> Answer:
        """The change of a manual-paint preview (module docstring, Preview of
        strokes): the pending edits as they would be after a paint of the
        strokes, near the site and the strokes, less the voxels that keep
        their dseg label. Raises ValueError as a paint does (paint_voxels),
        if the outputs were replaced, or if the dseg has no copy of the
        edits."""
        v = np.zeros((0, 3), np.int64)
        lab = np.zeros(0, np.int64)
        if strokes:
            v, lab = self.paint_voxels(strokes)
        with self.lock:
            self._check_outputs()
            edits = self._read_edits()
            if len(v):
                edits, _, _ = self._painted(edits, v, lab)
            pv, plab = self._pending(edits)
        # near: the box of the site and the strokes, half(params) each way
        pts = np.concatenate([np.asarray([site], np.int64), v])
        half = self.choices.half({})
        near = np.all((pv >= pts.min(0) - half) & (pv <= pts.max(0) + half), axis=1)
        pv, plab = pv[near], plab[near]
        keep = plab != np.asarray(self.labels()[tuple(pv.T)], np.int64)
        return Answer(pv[keep], plab[keep], {})

    # -------------------------------------------------------------- choices
    def window(
        self, site: Site, params: dict[str, Any], voxels: Arr | None = None
    ) -> tuple[Arr, Site]:
        """The labels (int64) in the box round a site that the choice with
        these params reads (Choices.half), and the box's first voxel. With
        voxels (N, 3), the box round the site and the voxels."""
        lab = self.labels()
        half = self.choices.half(params)
        c = np.asarray(site, np.int64).reshape(1, 3)
        if voxels is not None and len(voxels):
            c = np.concatenate([c, np.asarray(voxels, np.int64).reshape(-1, 3)])
        lo = np.clip(c.min(0) - half, 0, np.array(lab.shape))
        hi = np.clip(c.max(0) + half + 1, 0, np.array(lab.shape))
        box = np.array(lab[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]], np.int64)
        return box, (int(lo[0]), int(lo[1]), int(lo[2]))

    def _preview(
        self, site: Site, choice: str, params: dict[str, Any]
    ) -> dict[str, Any]:
        """The preview of accept-fix, of apply-wall, or of a manual-paint with
        no voxel to change, computed here."""
        t0 = time.perf_counter()
        none = np.zeros((0, 3), np.int64)
        if choice == MANUAL:
            p = Preview(none, none, False)
        else:
            _, v, _ = self._fix(site) if choice == ACCEPT else self._wall(site)
            p = Preview(v, none, False)
        return _preview_dict(p, t0)

    def _remote(
        self,
        box: Arr,
        lo: Site,
        site: Site,
        choice: str,
        params: dict[str, Any],
        stops: int,
        change: Answer | None = None,
    ) -> dict[str, Any]:
        """The preview of a choice computed by the worker process (started if
        there is none). stops: self._stops when the job started; change: the
        voxels of manual-paint (Choices.preview). Raises
        PreviewError if it fails, if a newer preview stops the worker, or if
        the worker ends without a result."""
        t0 = time.perf_counter()
        with self._wlock:
            if self._stops != stops:
                raise PreviewError("replaced by a newer preview")
            w = self._worker
            if w is None or not w.proc.is_alive():
                if w is not None:  # ended while idle
                    w.conn.close()
                w = self._worker = self._start_worker()
        try:
            w.conn.send((self.choices, box, lo, site, choice, params, change))
            tag, val = w.conn.recv()
        except (EOFError, OSError):
            w.proc.join()
            with self._wlock:
                if self._worker is w:
                    self._worker = None
            w.conn.close()
            if w.replaced:
                raise PreviewError("replaced by a newer preview") from None
            raise PreviewError(
                f"the preview worker ended without a result (exit code "
                f"{w.proc.exitcode})"
            ) from None
        if tag != "ok":
            raise PreviewError(val)
        return _preview_dict(val, t0)

    @staticmethod
    def _start_worker() -> _Worker:
        ctx = multiprocessing.get_context("spawn")
        here, there = ctx.Pipe()
        proc = ctx.Process(
            target=_preview_worker, args=(there,), daemon=True, name="preview"
        )
        proc.start()
        there.close()  # so that recv sees the worker's end (EOFError)
        return _Worker(proc, here)

    def _stop_worker(self, replaced: bool = True) -> None:
        """Stop the worker process (terminate, join); the job that waits on it
        fails (_remote)."""
        with self._wlock:
            w, self._worker = self._worker, None
            self._stops += 1
        if w is not None:
            w.replaced = replaced
            w.proc.terminate()
            w.proc.join()

    def close(self) -> None:
        """Stop the preview worker and wait for its job to end."""
        self._stop_worker(replaced=False)
        self._sstops += 1
        for jobs in (self.jobs, self.sjobs):
            th = jobs.thread
            if th is not None:
                th.join()

    def preview_key(
        self,
        site: Site,
        choice: str,
        params: dict[str, Any],
        change: Answer | None = None,
    ) -> str:
        """The job key of a preview: the SHA-256 of its site, choice, params and
        the SHA-256 of the edits as the review last read or wrote them; with
        a change (manual-paint), of its voxels and labels in place of the
        edits."""
        sha = None if self._cur is None else self._cur.sha
        if change is not None:
            sha = hashlib.sha256(
                np.ascontiguousarray(change.voxels, np.int64).tobytes()
                + np.ascontiguousarray(change.labels, np.int64).tobytes()
            ).hexdigest()
        text = json.dumps([list(site), choice, params, sha], sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()[:24]

    def preview(
        self,
        site: str,
        choice: str,
        params: dict[str, Any],
        strokes: Sequence[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """The preview, or a job that computes it (module docstring): the
        newest request wins. manual-paint takes the strokes not yet submitted
        (a list, maybe empty; module docstring, Preview of strokes), and no
        other choice takes strokes."""
        self._need()
        c = parse_site(site)
        self._find(c)
        if (choice == MANUAL) != (strokes is not None):
            raise ValueError(
                "strokes go with the choice manual-paint, and only with it"
            )
        params = dict(params or {})
        change: Answer | None = None
        if choice == MANUAL:
            assert strokes is not None
            change = self._strokes_change(c, strokes)
            if not len(change.voxels):
                return self._preview(c, choice, params)
        elif choice in (ACCEPT, APPLY):
            return self._preview(c, choice, params)
        key = self.preview_key(c, choice, params, change)
        with self._plock:
            st = self.jobs.status()
            if st["status"] == "running" and st["key"] == key:
                return dict(status="running", job=key)
            if st["status"] == "running":
                self._stop_worker()
                th = self.jobs.thread
                if th is not None:
                    th.join()
            box, lo = self.window(c, params, None if change is None else change.voxels)
            stops = self._stops
            out = self.jobs.run(
                key,
                f"preview {choice} at {site_id(c)}",
                lambda log: self._remote(box, lo, c, choice, params, stops, change),
            )
            if out["status"] == "error":
                return dict(status="failed", job=key, error=out["error"])
        return self._outcome(key, self.jobs.wait(key, WAIT_S))

    def job(self, key: str) -> dict[str, Any]:
        """The state of the preview job key: its result when it is done."""
        return self._outcome(key, self.jobs.wait(key, 0))

    def _outcome(self, key: str, out: dict[str, Any]) -> dict[str, Any]:
        if out["status"] == "done":
            try:
                return self.jobs.get(key)
            except KeyError:
                pass  # dropped from memory: reported as no job, below
        elif out["status"] == "error":
            return dict(status="failed", job=key, error=out["error"])
        elif out["status"] == "running":
            return dict(status="running", job=key)
        raise ValueError(f"no preview job {key}")

    def answer(
        self,
        site: str,
        choice: str,
        params: dict[str, Any],
        seconds: float,
        strokes: Sequence[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """The choice's voxels at the site, written into the edits, then
        appended to the log with the reviewer time (module docstring). manual-paint
        takes the strokes of the paint mode, and no other choice takes
        strokes. Returns the answer's Id, the site's kind and how it was
        chosen (shown to the page only now, for a random site), the number of
        voxels written into the edits, and the depth of the undo stack.
        Nothing is written if the edits refuse the answer. The log append is
        the step after the write into the edits, under the edits' file lock
        (label_edits.update, after), so no other writer writes between the
        two. If the log refuses the answer, the edits are written back under
        that lock and no undo entry is pushed, so the edits and the undo
        stack are as they were, and the error is the log's."""
        s = self._need()
        self._need_editing()
        c = parse_site(site)
        r = self._find(c)
        if (choice == MANUAL) != (strokes is not None):
            raise ValueError(
                "strokes go with the choice manual-paint, and only with it"
            )
        params = dict(params or {})
        if choice == MANUAL:
            assert strokes is not None
            v, lab = self.paint_voxels(strokes)
            a = Answer(v, lab, params)
        elif choice == ACCEPT:
            fid, v, lab = self._fix(c)
            a = Answer(v, lab, {"Fix": fid})
        elif choice == APPLY:
            move, v, lab = self._wall(c)
            a = Answer(v, lab, {"Move": move})
        else:
            box, lo = self.window(c, params)
            a = self.choices.answer(box, lo, c, choice, params)
        ids: list[int] = []

        def append(inp: Arr) -> None:
            # the eraser's voxels: the log records the label they take
            logged = np.where(a.labels == label_edits.INPUT, inp, a.labels)
            ids.append(
                self.log.answer(
                    s,
                    c,
                    choice,
                    a.voxels,
                    logged,
                    self.dseg_sha,
                    float(seconds),
                    params=a.params,
                )
            )

        with self.lock:
            undo, _ = self._commit(a.voxels, a.labels, append)
        return dict(
            answer=ids[0],
            kind=r["kind"],
            how=r["how"],
            rank=r["rank"],
            voxels=len(a.voxels),
            edited=len(undo),
            undo_depth=len(self.undo),
        )

    def scribble(self, strokes: list[dict[str, Any]], seconds: float) -> dict[str, Any]:
        """Strokes, each {class, voxels}, appended as one scribble (module
        docstring: a voxel in two strokes stays in the later one;
        stroke_voxels)."""
        s = self._need()
        if not strokes:
            raise ValueError("a scribble needs at least one stroke")
        out = [(int(c), v) for c, v in stroke_voxels(strokes, "class")]
        with self.lock:
            aid = self.log.scribble(s, out, self.dseg_sha, float(seconds))
        return dict(answer=aid, strokes=len(out), voxels=sum(len(v) for _, v in out))

    # -------------------------------------------------------------- regenerate
    def regenerate_argv(self) -> list[str]:
        """The regenerate command with its arguments (module docstring,
        Regenerate): --uncorrected for a dseg made with it, no --edits for
        the standard edits file, --edits for
        another file with edits, --no-edits for another file that is not
        there. Raises ValueError if the dseg is not the one that the command
        writes in the dseg's derivatives root."""
        inp = (self.inputs or white_dseg.input_labels(self.dseg)).resolve()
        dseg = self.dseg.resolve()
        root = dseg.parents[3] if len(dseg.parents) > 3 else dseg.parent
        if derivative_path(root, entities(inp), "dseg", ".nii.gz", desc="wmtopo") != (
            dseg
        ):
            raise ValueError(
                f"{dseg}: not the dseg that regenerate writes from "
                f"{inp.name} in a derivatives root"
            )
        argv = [*self.regenerate_command, str(inp), "--root", str(root)]
        if not self.corrected:
            argv.append("--uncorrected")
        edits = self.edits.resolve()
        try:
            standard: Path | None = label_edits.standard_path(inp, self.hemi)
        except ValueError:  # the input labels are not in a derivatives root
            standard = None
        if standard is not None and edits == standard.resolve():
            return argv
        if label_edits.edits_paths(self.edits)["sidecar"].exists():
            return [*argv, "--edits", str(edits)]
        return [*argv, "--no-edits"]

    # -------------------------------------------------------------- surface preview
    def _surface(self) -> SP.SurfacePreview:
        """The working state (module docstring, Surface preview), made at the
        first call, in a job: the stored field (white_surf.read_field, its
        SHA-256 checked: one read of the file), the surface's BlockCells and
        the field's FilledLabels; the edits that the stored field follows are
        the dseg's copy of the edits. Raises ValueError if the viewer has no
        white surface or no field, or if the field is not the dseg's."""
        if self._sp is None:
            from baillarger import backend, white_surf
            from baillarger.bids import read_sidecar, sidecar_path

            if self.surface is None or self.field_path is None:
                raise ValueError("no white surface: the surface preview needs --white")
            if not self.field_path.exists():
                raise ValueError(
                    f"{self.field_path.name}: the white surface has no antialiased "
                    f"field; regenerate the white surface (white_surf writes it)"
                )
            field, side = white_surf.read_field(self.field_path)
            if self.dseg_sha not in side["SourcesSHA256"].values():
                raise ValueError(
                    f"{self.field_path.name}: the field is not the dseg's; "
                    f"regenerate the white surface"
                )
            if tuple(field.shape) != self.shape:
                raise ValueError(f"{self.field_path.name}: not on the dseg's grid")
            surf = read_sidecar(sidecar_path(self.surface), white_surf.SURF_SPEC)
            with self.lock:
                start = self._dseg_edits()
            self._sp = SP.SurfacePreview(
                field,
                int(surf["BlockCells"]),
                side["FilledLabels"],
                self.labels,
                start,
                backend.device(self.device),
                CORTEX_LABEL[self.hemi],
            )
        return self._sp

    def _surface_pending(self, edits: label_edits.Edits) -> tuple[Arr, Arr]:
        with self.lock:
            return self._pending(edits)

    def _surface_region(
        self, group: Arr, pv: Arr, plab: Arr
    ) -> tuple[SP.Box, Arr, Arr]:
        """The region of a group of changed voxels (surface_preview.Region): the
        pending edits within Choices.half({}) voxels of the group that change
        a dseg label are the change of the correction (as a manual-paint
        preview: Choices.preview, with a site in the group); the region is the
        box that the correction reads (window); its entries are the pending
        edits in it that change a dseg label, then the labels of the
        correction, which win. Raises ValueError if the choices give no labels
        of a correction."""
        lab = self.labels()
        half = self.choices.half({})
        near = np.all((pv >= group.min(0) - half) & (pv <= group.max(0) + half), axis=1)
        cv, cl = pv[near], plab[near]
        keep = cl != np.asarray(lab[tuple(cv.T)], np.int64)
        change = Answer(cv[keep], cl[keep], {})
        site = (int(group[0, 0]), int(group[0, 1]), int(group[0, 2]))
        box, lo = self.window(site, {}, np.concatenate([group, change.voxels]))
        region: SP.Box = (
            slice(lo[0], lo[0] + box.shape[0]),
            slice(lo[1], lo[1] + box.shape[1]),
            slice(lo[2], lo[2] + box.shape[2]),
        )
        inr = SP.in_box(pv, region)
        nv, nl = pv[inr], plab[inr]
        if len(change.voxels):
            p = self.choices.preview(box, lo, site, MANUAL, {}, change)
            if len(p.correction):
                if p.correction_labels is None:
                    raise ValueError(
                        "the choices give no labels of the correction: no "
                        "surface preview"
                    )
                nv = np.concatenate([nv, p.correction])
                nl = np.concatenate([nl, p.correction_labels])
        # a voxel given twice keeps its later label (the correction's)
        idx = np.ravel_multi_index(tuple(nv.T), self.shape) if len(nv) else nv[:, 0]
        _, last = np.unique(idx[::-1], return_index=True)
        pick = len(nv) - 1 - last
        nv, nl = nv[pick], nl[pick]
        keep = nl != np.asarray(lab[tuple(nv.T)], np.int64)
        return region, nv[keep], nl[keep]

    def surface_preview(
        self, strokes: Sequence[dict[str, Any]], since: int = -1
    ) -> dict[str, Any]:
        """The surface preview of the edits and the strokes not yet submitted
        (module docstring, Surface preview), or a job that computes it; the
        newest request wins. since: the revision of the working blocks that
        the page has (-1: none). Raises ValueError as a paint does for the
        strokes (paint_voxels), and if the outputs were replaced."""
        v = lab = None
        if strokes:
            v, lab = self.paint_voxels(strokes)
        if self.surface is None:
            raise ValueError("no white surface: the surface preview needs --white")
        with self.lock:
            self._check_outputs()
            edits = self._read_edits()
            after = edits
            if v is not None and lab is not None:
                after, _, _ = self._painted(edits, v, lab)
        rev = 0 if self._sp is None else self._sp.state.revision
        h = hashlib.sha256()
        for a in (edits.index, edits.label, after.index, after.label):
            h.update(np.ascontiguousarray(a).tobytes())
            h.update(b"|")
        h.update(str(rev).encode())
        key = h.hexdigest()[:24]
        with self._splock:
            st = self.sjobs.status()
            if st["status"] == "running" and st["key"] == key:
                return dict(status="running", job=key)
            if st["status"] == "running":
                self._sstops += 1  # the running job stops at its next group
                th = self.sjobs.thread
                if th is not None:
                    th.join()
            stops = self._sstops
            out = self.sjobs.run(
                key,
                "surface preview",
                lambda log: self._surface_work(
                    edits, after, stops, key, 0 if v is None else len(v)
                ),
            )
            if out["status"] == "error":
                return dict(status="failed", job=key, error=out["error"])
        return self._soutcome(key, self.sjobs.wait(key, WAIT_S), since)

    def _surface_work(
        self,
        edits: label_edits.Edits,
        after: label_edits.Edits,
        stops: int,
        key: str = "",
        stroke_voxels: int = 0,
    ) -> dict[str, Any]:
        """The job of a surface preview: the working state taken to edits (kept),
        then a copy of it taken to after (the preview, dropped). Raises
        Stopped when a newer request stops it. The grow log gets one line."""
        t0 = time.perf_counter()
        glog = self.grow_log

        def stop() -> bool:
            return self._sstops != stops

        try:
            sp = self._surface()
            st = sp.state
            kept = sp.change(
                st, edits, self._surface_pending, self._surface_region, stop
            )
            pv = st.copy()
            solves = sp.change(
                pv, after, self._surface_pending, self._surface_region, stop
            )
        except SP.Stopped:
            if glog is not None:
                glog.append(
                    "surface", job=key, stroke_voxels=stroke_voxels, stopped=True
                )
            raise
        except Exception as e:
            if glog is not None:
                glog.append(
                    "surface", job=key, stroke_voxels=stroke_voxels, error=str(e)
                )
            raise
        if glog is not None:
            glog.append(
                "surface",
                job=key,
                stroke_voxels=stroke_voxels,
                revision=st.revision,
                kept=[s.summary() for s in kept],
                solves=[s.summary() for s in solves],
                preview_blocks=sum(
                    1 for m in pv.blocks.values() if m.revision > st.revision
                ),
                seconds=time.perf_counter() - t0,
            )
        return dict(
            revision=st.revision,
            cells=sp.cells,
            working=dict(st.blocks),
            preview={b: m for b, m in pv.blocks.items() if m.revision > st.revision},
            solves=[s.summary() for s in solves],
            kept=[s.summary() for s in kept],
            field=pv.field,
            seconds=time.perf_counter() - t0,
        )

    def _sresult(self, key: str) -> dict[str, Any]:
        try:
            return self.sjobs.get(key)
        except KeyError:
            raise ValueError(f"no surface preview job {key}") from None

    def _soutcome(self, key: str, out: dict[str, Any], since: int) -> dict[str, Any]:
        """A surface preview job's state as the page gets it: when it is done,
        the revision of the working blocks, the preview's block ids and the
        working blocks that changed after since, the radius used (the largest
        of the preview's solves; None: no solve), and each solve."""
        if out["status"] == "error":
            return dict(status="failed", job=key, error=out["error"])
        if out["status"] == "running":
            return dict(status="running", job=key)
        if out["status"] != "done":
            raise ValueError(f"no surface preview job {key}")
        r = self._sresult(key)
        radii = [s["radius"] for s in r["solves"]]
        return dict(
            status="done",
            job=key,
            revision=r["revision"],
            since=since,
            cells=r["cells"],
            blocks=[list(b) for b in r["preview"]],
            working=[list(b) for b, m in r["working"].items() if m.revision > since],
            radius=max(radii) if radii else None,
            solves=r["solves"],
            kept=r["kept"],
            seconds=r["seconds"],
        )

    def surface_job(self, key: str, since: int = -1) -> dict[str, Any]:
        """The state of the surface preview job key (_soutcome)."""
        return self._soutcome(key, self.sjobs.wait(key, 0), since)

    def surface_mesh(self, key: str, since: int = -1) -> bytes:
        """The meshes of a finished surface preview (viewer.columns.encode):
        the header's blocks are rows [i, j, k, nv, nf, kind], kind 0 a working
        block that changed after since, kind 1 a block of the preview; the
        arrays v (float32, voxel coordinates of the grid), f (int32, each
        block's faces into its own vertices) and c (uint8, 1 at a vertex at the
        cortex label), block after block."""
        from baillarger.viewer.columns import encode

        r = self._sresult(key)
        rows, arrays = SP.block_payload(
            [(b, m, 0) for b, m in r["working"].items() if m.revision > since]
            + [(b, m, 1) for b, m in r["preview"].items()]
        )
        return encode(
            dict(revision=r["revision"], cells=r["cells"], blocks=rows), arrays
        )

    def surface_cut(
        self, key: str, axis: int, mm: float
    ) -> tuple[bytes, dict[str, str]]:
        """The cut (viewer.outlines.plane_cut) of the blocks that a finished
        surface preview shows in place of the surface's (the working blocks
        with the preview's over them) by the plane of world axis axis at mm:
        float32 segment ends in world mm, the contact's first, and the header
        with their number, as /outline gives them (outlines.encode)."""
        from baillarger.viewer.outlines import (
            Outline,
            contact_header,
            encode,
            parted_cut,
        )

        if axis not in (0, 1, 2):
            raise ValueError(f"axis {axis} is not 0, 1 or 2")
        r = self._sresult(key)
        A = self.affine
        on = [np.zeros((0, 2, 3), np.float64)]
        off = list(on)
        faces = 0
        for m in SP.shown(r["working"], r["preview"]).values():
            if not len(m.f):
                continue
            w = m.v.astype(np.float64) @ A[:3, :3].T + A[:3, 3]
            if not w[:, axis].min() <= mm <= w[:, axis].max():
                continue
            faces += len(m.f)
            a, b = parted_cut(w, m.f.astype(np.int64), m.contact, axis, mm)
            on.append(a)
            off.append(b)
        seg = np.concatenate([*on, *off]).astype(np.float32)
        o = Outline(seg, "preview", faces, faces, sum(map(len, on)))
        return encode(o), contact_header(o)

    # -------------------------------------------------------------- routes
    def get(self, path: str, q: dict[str, str]) -> dict[str, Any]:
        if path == "/review/queue":
            return self.queue()
        if path == "/review/next":
            return self.next(q.get("site"))
        if path == "/review/preview":
            return self.job(q["job"])
        if path == "/review/pending":
            return self.pending()
        if path == "/review/surface-preview":
            return self.surface_job(q["job"], int(q.get("since", -1)))
        if path == "/review/grow":
            return self.grow_job(q["job"])
        raise KeyError(path)

    def get_bytes(
        self, path: str, q: dict[str, str]
    ) -> tuple[bytes, dict[str, str]] | None:
        """The body and the headers of the binary GET routes (the surface
        preview's mesh and cut), or None for a path that is not one of them."""
        if path == "/review/surface-preview/mesh":
            return self.surface_mesh(q["job"], int(q.get("since", -1))), {}
        if path == "/review/surface-preview/cut":
            return self.surface_cut(q["job"], int(q["axis"]), float(q["mm"]))
        return None

    def post(self, path: str, req: dict[str, Any]) -> dict[str, Any]:
        if path == "/review/session":
            if req.get("resume"):
                return dict(session=self.resume())
            if "random_share" not in req:
                raise ValueError("give the random share (0 to 1)")
            seed = req.get("seed")
            return dict(
                session=self.start(
                    float(req["random_share"]), None if seed is None else int(seed)
                )
            )
        if path == "/review/skip":
            return self.skip(str(req["site"]))
        if path == "/review/preview":
            st = req.get("strokes")
            return self.preview(
                str(req["site"]),
                str(req["choice"]),
                req.get("params") or {},
                None if st is None else list(st),
            )
        if path == "/review/answer":
            st = req.get("strokes")
            return self.answer(
                str(req["site"]),
                str(req["choice"]),
                req.get("params") or {},
                float(req["reviewer_seconds"]),
                None if st is None else list(st),
            )
        if path == "/review/scribble":
            return self.scribble(list(req["strokes"]), float(req["reviewer_seconds"]))
        if path == "/review/paint":
            gj = req.get("grow_job")
            return self.paint(list(req["strokes"]), None if gj is None else str(gj))
        if path == "/review/grow":
            return self.grow(list(req["strokes"]))
        if path == "/review/undo":
            return self.undo_last()
        if path == "/review/editing":
            on = req.get("on")
            if not isinstance(on, bool):
                raise ValueError("give on: true or false")
            return self.set_editing(on)
        if path == "/review/surface-preview":
            return self.surface_preview(
                list(req.get("strokes") or []), int(req.get("since", -1))
            )
        raise KeyError(path)


def route(
    h: Any, method: str, path: str, q: dict[str, str], req: dict[str, Any]
) -> bool:
    """Serve a /review/ route for handler h (its `wmreview`); False for any
    other path. 404: no review or no such route; 400: a bad request."""
    if not path.startswith("/review/"):
        return False
    rv: Review | None = getattr(h, "wmreview", None)
    if rv is None:
        h.send_error(404)
        return True

    try:
        out: dict[str, Any] | tuple[bytes, dict[str, str]] | None = None
        if method == "GET":
            out = rv.get_bytes(path, q)
        if out is None:
            out = rv.get(path, q) if method == "GET" else rv.post(path, req)
    except KeyError as exc:
        if exc.args and exc.args[0] == path:
            h.send_error(404)
        else:
            _error(h, f"missing {exc}")
        return True
    except Exception as exc:  # reported to the page; the server keeps serving
        _error(h, f"{type(exc).__name__}: {exc}")
        return True
    if isinstance(out, tuple):
        h.send(out[0], "application/octet-stream", headers=out[1])
        return True
    h.send(json.dumps(out, default=float).encode(), "application/json")
    return True


def _error(h: Any, msg: str) -> None:
    h.send(json.dumps(dict(error=msg)).encode(), "application/json", 400)


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        "--sites",
        type=Path,
        help="with --white: the review queue (a desc-wmsites_sites.tsv, wm-sites/1); "
        "needs --log",
    )
    ap.add_argument(
        "--log",
        type=Path,
        help="with --sites: the answer log (.jsonl, wm-edits/1), made if it is not "
        "there; there is no default path",
    )
    ap.add_argument(
        "--edits",
        type=Path,
        help="with --white: another label edits file (label-edits/1) than the "
        "standard one, for tests and scratch runs; editing is then on at start. "
        "Default: the standard edits file of the dseg's input labels "
        "(label_edits.standard_path), with editing off until it is switched on "
        "in the review pane",
    )
    ap.add_argument(
        "--grow-log",
        type=Path,
        help="with --white: write the grow brush's debugging log (.jsonl, "
        "grow-log/1) into this file; default: no grow log",
    )


def standard_edits(dseg: Path) -> Path:
    """The standard edits file of the dseg (module docstring, Editing): that
    of its input labels (white_dseg.input_labels) and its hemisphere
    (label_edits.standard_path). Raises ValueError (or OSError) if the dseg
    has no readable sidecar or its input labels are not in a derivatives
    root."""
    side = white_dseg.dseg_sidecar(Path(dseg))
    return label_edits.standard_path(
        white_dseg.input_labels(Path(dseg)), str(side["Hemisphere"])
    )


def for_white(
    a: argparse.Namespace,
    surf: Path,
    dseg: Path,
    labels: Callable[[], Arr],
    affine: Arr,
    echoes: Sequence[Path] | None = None,
) -> Review | None:
    """The review of --white mode: with --sites (--log is then needed), or
    paint only without. The edits file: --edits (editing on at start), else
    the standard one of the dseg (standard_edits; editing off at start).
    None only without --sites and --edits when the dseg has no standard
    edits file (no readable sidecar, or input labels outside a derivatives
    root): the viewer then has no review. echoes: echoes 2 and 3, for the
    grow brush (None: the grow brush is off)."""
    if a.sites is None and a.log is not None:
        raise ValueError("--log needs --sites")
    if a.sites is not None and a.log is None:
        raise ValueError("--sites needs --log: the log's path (there is no default)")
    edits = a.edits
    if edits is None:
        try:
            edits = standard_edits(dseg)
        except (ValueError, OSError) as exc:
            if a.sites is not None:
                raise ValueError(
                    f"no standard edits file for {dseg} ({exc}): give --edits"
                ) from exc
            print(f"review: none ({exc})", flush=True)
            return None
    sites = a.sites is not None
    return Review(
        a.sites,
        a.log,
        edits,
        dseg,
        labels,
        affine,
        (lambda n, seed: read_random_sites(surf, n, seed)) if sites else None,
        surface=surf,
        echoes=echoes,
        editing=a.edits is not None,
        grow_log=getattr(a, "grow_log", None),
    )


def check_log(path: Path) -> int:
    """The number of records of the log at path, read with phase 1.3's reader
    (which checks every record)."""
    return len(read_log(path).records)
