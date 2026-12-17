"""Work item 2 of docs/plans/patch-outside-in.md: what the surface candidates
share. The band round the label's face, the outside's connection rule, the
pieces of the outside, the mesh of a surface field, the surface files, and the
surface's disc (the geodesic 5 mm disc round the centre).

The files of one candidate's run, in its directory OUT:
- field.nii.gz: φ, float32 on the box's grid, > 0 in tissue;
- surface_step-NNN.surf.gii (+ .json): the mesh at φ = 0, scanner mm, normals
  into the tissue (marching_tetrahedra orients them toward increasing φ),
  written as the Σ steps are (sigma_steps.write_step), NNN = the candidate's
  step number (STEPS);
- run.json.
The same surface is also written into a shared directory (the viewer's
--sigma-dir), with key.json there mapping the step numbers to the candidates.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

import patch_lib as PL
from baillarger import antialias
from baillarger.mesh import marching_tetrahedra
from baillarger.mesh_graph import edge_graph
from baillarger.surface_remesh import closest_on
from baillarger.viewer.flatmap import geodesic_patch
from baillarger.viewer.inflation import vertex_faces
from sigma_steps import write_step

#: the step number of each candidate in the shared surface directory
STEPS = {"S0": 0, "S1-echo1": 1, "S1-echoes123": 2, "S2": 3, "S3-echoes23": 4, "S3-echoes123": 5}
#: the band: voxels within this many voxels of the label's face
BAND_VOX = 4.0
#: the surface's disc: geodesic radius (mm)
DISC_MM = 5.0
FIELD = "field.nii.gz"


def label_distance(box: PL.PatchBox) -> np.ndarray:
    """The signed distance to the label's face in voxels (antialias's
    convention: +-1/2 next to it, > 0 in tissue), clipped well beyond the band."""
    return antialias.signed_distance(box.tissue, BAND_VOX + 8.0)


def band(box: PL.PatchBox) -> np.ndarray:
    """The voxels within BAND_VOX voxels of the label's face."""
    return np.abs(label_distance(box)) <= BAND_VOX


def connected_outside(band_mask: np.ndarray, dark: np.ndarray, label_out: np.ndarray) -> np.ndarray:
    """The plan's connection rule (S1): the outside is every 6-connected part
    of {band & dark} ∪ {beyond the band & label outside} that holds a voxel
    beyond the band. dark: the band voxels that the image calls outside
    (m > 0.5); label_out: the label's outside (φ₀ < 0)."""
    cand = (band_mask & dark) | (~band_mask & label_out)
    lab, n = ndi.label(cand)
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[~band_mask & label_out])] = True
    keep[0] = False
    out: np.ndarray = keep[lab]
    return out


def outside_pieces(outside: np.ndarray) -> int:
    """The number of 6-connected pieces of the outside."""
    return int(ndi.label(outside)[1])


def sign_changes(phi: np.ndarray, box: PL.PatchBox, band_mask: np.ndarray) -> dict[str, int]:
    """The counts the plan asks of a field against the label: label-0 voxels
    that became tissue, tissue voxels that became outside, the voxels at the
    band's edge (inside the band, with a 6-neighbour beyond it) where the field
    and the label differ in sign, and the outside's pieces before and after."""
    t_new = phi > 0
    edge = band_mask & ndi.binary_dilation(~band_mask)
    return dict(
        OutsideToTissue=int((~box.tissue & t_new).sum()),
        TissueToOutside=int((box.tissue & ~t_new).sum()),
        BandEdgeSignDiffers=int((edge & (t_new != box.tissue)).sum()),
        OutsidePiecesLabel=outside_pieces(~box.tissue),
        OutsidePiecesField=outside_pieces(~t_new),
    )


# ------------------------------------------------------------------ meshes and files

@dataclass
class Surface:
    """A surface of a run: vertices in box voxels and in scanner mm, faces,
    vertex normals into the tissue (unit, scanner mm)."""

    V_vox: np.ndarray
    V_mm: np.ndarray
    F: np.ndarray

    @property
    def normals(self) -> np.ndarray:
        from baillarger.mesh_checks import vertex_normals

        n = vertex_normals(self.V_mm, self.F)
        out: np.ndarray = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
        return out


def mesh_of(phi: np.ndarray, box: PL.PatchBox) -> Surface:
    """marching_tetrahedra of φ at 0 (normals toward increasing φ: into the tissue)."""
    V, F = marching_tetrahedra(np.asarray(phi, np.float64), 0.0)
    return Surface(V, box.to_mm(V), np.asarray(F, np.int64))


def write_surface(out: Path, name: str, phi: np.ndarray, box: PL.PatchBox,
                  shared: Path | None = None, meta: dict | None = None) -> Surface:
    """field.nii.gz and surface_step-NNN.surf.gii in out (and the surface in
    shared, with key.json updated). Returns the surface."""
    out = Path(out)
    box.save(out / FIELD, phi)
    s = mesh_of(phi, box)
    step = STEPS[name]
    m = {"Candidate": name, **(meta or {})}
    write_step(out, "surface", step, s.V_mm, s.F, m)
    if shared is not None:
        write_step(Path(shared), "surface", step, s.V_mm, s.F, m)
        kp = Path(shared) / "key.json"
        key = json.loads(kp.read_text()) if kp.exists() else {}
        key[f"{step:03d}"] = name
        kp.write_text(json.dumps(dict(sorted(key.items())), indent=1))
    return s


def read_field(out: Path) -> np.ndarray:
    return PL.load_nifti(Path(out) / FIELD)


def read_surface(out: Path, box: PL.PatchBox) -> Surface:
    """The surface written in out (the one surface_step-*.surf.gii there)."""
    found = sorted(Path(out).glob("surface_step-*.surf.gii"))
    if len(found) != 1:
        raise FileNotFoundError(f"{out}: {len(found)} surface files, need one")
    pts, tri = nib.load(found[0]).agg_data(("pointset", "triangle"))
    V_mm = np.asarray(pts, np.float64)
    return Surface(box.to_vox(V_mm), V_mm, np.asarray(tri, np.int64))


# ------------------------------------------------------------------ the disc

@dataclass
class Disc:
    """The surface's disc: the geodesic ball of DISC_MM round the vertex
    nearest the centre voxel's closest surface point."""

    v0: int
    faces_local: np.ndarray   # disc faces, local vertex numbers
    orig: np.ndarray          # disc vertex -> mesh vertex (copy 0 is v0)
    dist: np.ndarray          # graph distance from v0 (mm)
    vertex_in: np.ndarray     # (nv,) bool over the mesh's vertices
    face_in: np.ndarray       # (nf,) bool over the mesh's faces: all three vertices in

    def graph_inputs(self) -> None:  # for symmetry with flat maps; nothing to do
        return None


def mesh_graph_of(s: Surface, box: PL.PatchBox) -> tuple:
    """G (edge_graph in mm) and vf (vertex -> faces) as viewer/flatmap.py builds them."""
    G = edge_graph(s.V_vox, s.F, box.vox)
    vf = vertex_faces(s.F, len(s.V_vox))
    return G, vf


def disc(s: Surface, box: PL.PatchBox, R: float = DISC_MM) -> Disc:
    c_mm = box.to_mm(box.centre.astype(np.float64))[None]
    Q, _, _ = closest_on(s.V_mm, s.F, c_mm)
    v0 = int(np.argmin(np.linalg.norm(s.V_mm - Q[0], axis=1)))
    G, vf = mesh_graph_of(s, box)
    fl, orig, dist = geodesic_patch(G, vf, s.F, v0, R)
    vin = np.zeros(len(s.V_mm), bool)
    vin[orig] = True
    fin = vin[s.F].all(1)
    return Disc(v0, fl, orig, dist, vin, fin)


def disc_share(s: Surface, d: Disc, box: PL.PatchBox, patch: np.ndarray) -> float:
    """The share of the patch's cortex voxels whose closest surface point is in
    the disc (its face has all three vertices in it)."""
    P = box.to_mm(np.argwhere(patch).astype(np.float64))
    _, _, face = closest_on(s.V_mm, s.F, P)
    return float(d.face_in[face].mean())


# ------------------------------------------------------------------ the outline figure

COLOURS = {"S0": "cyan", "S1-echo1": "yellow", "S1-echoes123": "orange", "S2": "lime",
           "S3-echoes23": "magenta", "S3-echoes123": "red"}


def outline_figure(box: PL.PatchBox, fields: dict[str, np.ndarray], path: Path, echo: int = 0,
                   offsets_mm: tuple[float, ...] = (0.0,), title: str = "") -> Path:
    """The φ = 0 outlines of the fields (by candidate name) over one echo
    (0-based), in the three planes through the centre, shifted by each of
    offsets_mm along the plane's normal axis (rows: offsets; columns: the
    plane's axis i, j, k). Grid voxel numbers on the axes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = "ijk"
    c = box.centre
    nr = len(offsets_mm)
    fig, axs = plt.subplots(nr, 3, figsize=(21, 7 * nr), squeeze=False)
    for r, off in enumerate(offsets_mm):
        for ax in range(3):
            o = [d for d in range(3) if d != ax]
            s = int(np.clip(c[ax] + round(off / box.vox[ax]), 0, box.shape[ax] - 1))
            sl: list = [slice(None)] * 3
            sl[ax] = s
            t = tuple(sl)
            ext = [box.lo[o[0]] - 0.5, box.lo[o[0]] + box.shape[o[0]] - 0.5,
                   box.lo[o[1]] - 0.5, box.lo[o[1]] + box.shape[o[1]] - 0.5]
            X = np.arange(box.shape[o[0]]) + box.lo[o[0]]
            Y = np.arange(box.shape[o[1]]) + box.lo[o[1]]
            p = axs[r, ax]
            im = box.echoes[echo][t]
            p.imshow(im.T, cmap="gray", origin="lower", extent=ext, vmin=0,
                     vmax=np.percentile(im, 99.5), interpolation="nearest")
            for k, (name, phi) in enumerate(fields.items()):
                f = phi[t]
                if (f > 0).any() and (f <= 0).any():
                    p.contour(X, Y, f.T, [0.0], colors=COLOURS.get(name, f"C{k}"), linewidths=0.8)
            p.set_title(f"echo {echo + 1}, {names[ax]} = {s + box.lo[ax]} ({off:+.1f} mm)", fontsize=10)
            p.set_xlabel(names[o[0]])
            p.set_ylabel(names[o[1]])
    from matplotlib.lines import Line2D

    axs[0, 0].legend(handles=[Line2D([], [], color=COLOURS.get(n, f"C{k}"), label=n)
                              for k, n in enumerate(fields)], loc="upper right", fontsize=8)
    fig.suptitle(title or "surface outlines (φ = 0)", fontsize=12)
    plt.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=70)
    plt.close()
    return path
