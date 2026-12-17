"""The regions of cortex far from the WM (baillarger.far_cortex) in the viewer.

With --far-cortex DSEG (a desc-farcortex_dseg.nii.gz, docs/formats/far-
cortex.md), the regions' map is a named volume ("farcortex", a label image,
baillarger.viewer.volumes) that the slices can show, and the table next to it
is the list that the page steps through (static/far.js): largest region first,
the crosshair to each region's deepest voxel. The map and the table are read
once: after a new run of the check, start the viewer again.

Routes (route):
- /far/regions: {file, rows}: the table's rows (far_cortex.read_table), each
  with `mm`, its deepest voxel's centre in world mm (the map's affine), and
  `lo`, `hi`: the world box of the region's voxels (their outer faces), so
  that the page can zoom to it. The boxes are read from the map on the first
  call. 404: no --far-cortex.
"""

import argparse
import threading
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from baillarger.far_cortex import read_table
from baillarger.viewer.bricks import nifti
from baillarger.viewer.volumes import Volumes

#: the named volume of the map, and its colour table's name
NAME = "farcortex"
#: the regions' colours, in turn by index, so that neighbours differ
RGB = (
    (255, 64, 160),
    (64, 200, 255),
    (255, 200, 40),
    (150, 90, 255),
    (60, 230, 120),
    (255, 120, 40),
)


def colour_table(n: int) -> dict[str, dict[str, Any]]:
    """The colour table of n regions (volumes.colour_table's form): region i
    (1 to n) is far-i, with the colours RGB in turn."""
    return {
        str(i): dict(name=f"far-{i}", rgba=[*RGB[(i - 1) % len(RGB)], 255])
        for i in range(1, n + 1)
    }


class FarRegions:
    """The regions of the map at path and its table (the module docstring)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        name = self.path.name
        if not name.endswith("_dseg.nii.gz"):
            raise ValueError(f"{name}: not a far-cortex map (_dseg.nii.gz)")
        self.table = self.path.with_name(name.removesuffix(".nii.gz") + ".tsv")
        if not self.path.is_file() or not self.table.is_file():
            raise ValueError(
                f"{name}: the map or its table {self.table.name} is missing"
            )
        aff = np.asarray(nifti(self.path).affine, np.float64)
        rows = read_table(self.table)
        for r in rows:
            ijk = np.array([r["i"], r["j"], r["k"], 1.0])
            r["mm"] = [round(float(x), 4) for x in (aff @ ijk)[:3]]
        self.rows = rows
        self.affine = aff
        self._boxes = False
        self._lock = threading.Lock()

    def boxes(self) -> None:
        """Each row's lo and hi: the world box of its region's voxels."""
        with self._lock:
            if self._boxes:
                return
            m = np.asarray(nifti(self.path).dataobj)
            sl = ndi.find_objects(m, max_label=len(self.rows))
            for r in self.rows:
                s = sl[r["index"] - 1]
                if s is None:  # not in the map: the deepest voxel alone
                    s = tuple(slice(r[c], r[c] + 1) for c in "ijk")
                c = np.array(
                    [
                        [a, b, d, 1.0]
                        for a in (s[0].start - 0.5, s[0].stop - 0.5)
                        for b in (s[1].start - 0.5, s[1].stop - 0.5)
                        for d in (s[2].start - 0.5, s[2].stop - 0.5)
                    ]
                )
                w = (self.affine @ c.T)[:3]
                r["lo"] = [round(float(x), 4) for x in w.min(1)]
                r["hi"] = [round(float(x), 4) for x in w.max(1)]
            self._boxes = True

    def list(self) -> dict[str, Any]:
        self.boxes()
        return dict(file=self.path.name, rows=self.rows)


def add_arguments(ap: argparse.ArgumentParser) -> None:
    ap.add_argument(
        "--far-cortex",
        type=Path,
        help="the regions of cortex far from the WM (a desc-farcortex_dseg.nii.gz "
        "of baillarger.far_cortex): a list to step through, and a label overlay",
    )


def for_args(a: argparse.Namespace, volumes: Volumes) -> FarRegions | None:
    """The regions of --far-cortex, if given, with their map added to volumes.
    ValueError: the map or its table is missing."""
    path = getattr(a, "far_cortex", None)
    if path is None:
        return None
    far = FarRegions(path)
    volumes.tables[NAME] = colour_table(len(far.rows))
    volumes.add_nifti(NAME, far.path, "labels", NAME)
    return far


def route(h: Any, path: str, q: dict[str, str]) -> bool:
    """Serve a /far route for handler h (its `far`); False for any other path."""
    if not path.startswith("/far/"):
        return False
    far: FarRegions | None = getattr(h, "far", None)
    if far is None or path != "/far/regions":
        h.send_error(404)
        return True
    h.send_json(far.list)
    return True
