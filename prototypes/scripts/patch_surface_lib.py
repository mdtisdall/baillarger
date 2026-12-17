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
STEPS = {"S0": 0, "S1-echo1": 1, "S1-echoes123": 2, "S2": 3, "S3-echoes23": 4, "S3-echoes123": 5,
         "S2c": 6, "S3c-echoes23": 7, "S3c-echoes123": 8}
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


def connection_rule(phi: np.ndarray, band_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """The connection rule on a field's result (S2c, S3c; decided by the
    planning session): every 6-connected piece of {φ < 0} that holds no voxel
    beyond the band is made tissue (φ = |φ|). Returns the new field, the
    voxels changed and the number of pieces changed."""
    lab, n = ndi.label(phi < 0)
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[~band_mask])] = True
    keep[0] = True
    changed = ~keep[lab]
    out = np.where(changed, np.abs(phi), phi).astype(np.float32)
    return out, changed, int(n + 1 - keep.sum())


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

COLOURS = {"S0": "cyan", "S1-echo1": "white", "S1-echoes123": "orange", "S2": "lime",
           "S3-echoes23": "magenta", "S3-echoes123": "red", "S2c": "springgreen",
           "S3c-echoes23": "violet", "S3c-echoes123": "salmon"}
#: the patch outline's colour in every progress figure
PATCH_COLOUR = "yellow"
#: the planes of every progress figure: (axis, grid index); the three through
#: the centre, then i = 614 (the sulcus open) and i = 598 (past its end)
VIEW_PLANES = ((0, int(PL.CENTRE[0])), (1, int(PL.CENTRE[1])), (2, int(PL.CENTRE[2])), (0, 614), (0, 598))
#: the figures show the patch's extent plus this margin (mm)
VIEW_MARGIN_MM = 2.0


def view_window(box: PL.PatchBox, patch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The box indices (lo, hi inclusive) of the patch's extent plus VIEW_MARGIN_MM."""
    idx = np.argwhere(patch)
    m = np.ceil(VIEW_MARGIN_MM / np.asarray(box.vox)).astype(int)
    lo = np.maximum(idx.min(0) - m, 0)
    hi = np.minimum(idx.max(0) + m, np.asarray(box.shape) - 1)
    return lo, hi


@dataclass
class ViewPlane:
    """One plane of a progress figure: the index into a box array (cropped to
    the window), the plane's two axes, their grid numbers and imshow extent."""

    ax: int
    grid: int
    t: tuple
    o: list[int]
    X: np.ndarray
    Y: np.ndarray
    ext: list[float]
    label: str


def view_planes(box: PL.PatchBox, patch: np.ndarray, offsets_vox: tuple[int, ...] = (0,)) -> list[list[ViewPlane]]:
    """The VIEW_PLANES in the window, one row per offset (voxels along each
    plane's axis). A plane beyond the box is clipped to its last slice."""
    lo, hi = view_window(box, patch)
    names = "ijk"
    rows = []
    for off in offsets_vox:
        row = []
        for ax, g in VIEW_PLANES:
            o = [d for d in range(3) if d != ax]
            s = int(np.clip(g - box.lo[ax] + off, 0, box.shape[ax] - 1))
            sl: list = [slice(lo[d], hi[d] + 1) for d in range(3)]
            sl[ax] = s
            X = np.arange(lo[o[0]], hi[o[0]] + 1) + box.lo[o[0]]
            Y = np.arange(lo[o[1]], hi[o[1]] + 1) + box.lo[o[1]]
            ext = [X[0] - 0.5, X[-1] + 0.5, Y[0] - 0.5, Y[-1] + 0.5]
            row.append(ViewPlane(ax, s + int(box.lo[ax]), tuple(sl), o, X, Y, ext,
                                 f"{names[ax]} = {s + int(box.lo[ax])}"))
        rows.append(row)
    return rows


def draw_plane(p, v: ViewPlane, image: np.ndarray, patch: np.ndarray) -> None:  # type: ignore[no-untyped-def]
    """The image (grey) and the patch outline (yellow) in one plane."""
    im = image[v.t]
    p.imshow(im.T, cmap="gray", origin="lower", extent=v.ext, vmin=0,
             vmax=np.percentile(im, 99.5), interpolation="nearest")
    pm = patch[v.t]
    if pm.any() and not pm.all():
        p.contour(v.X, v.Y, pm.T.astype(np.float32), [0.5], colors=PATCH_COLOUR, linewidths=1.0,
                  linestyles="dashed")
    names = "ijk"
    p.set_xlabel(names[v.o[0]])
    p.set_ylabel(names[v.o[1]])


def outline_figure(box: PL.PatchBox, fields: dict[str, np.ndarray], path: Path, echo: int = 0,
                   offsets_mm: tuple[float, ...] = (0.0,), title: str = "") -> Path:
    """The φ = 0 outlines of the fields (by candidate name) over one echo
    (0-based), zoomed to the patch plus VIEW_MARGIN_MM, with the patch outline
    (patch.nii.gz of the box's crop set, yellow dashed), in the VIEW_PLANES,
    each shifted by offsets_mm along its axis (rows: offsets). Grid voxel
    numbers on the axes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    patch = PL.patch_mask(box)
    nr, nc = len(offsets_mm), len(VIEW_PLANES)
    fig, axs = plt.subplots(nr, nc, figsize=(5.2 * nc, 5.2 * nr), squeeze=False)
    for r, off in enumerate(offsets_mm):
        row = [view_planes(box, patch, (int(round(off / box.vox[ax])),))[0][c]
               for c, (ax, _) in enumerate(VIEW_PLANES)]
        for c, v in enumerate(row):
            p = axs[r, c]
            draw_plane(p, v, box.echoes[echo], patch)
            for k, (name, phi) in enumerate(fields.items()):
                f = phi[v.t]
                if (f > 0).any() and (f <= 0).any():
                    p.contour(v.X, v.Y, f.T, [0.0], colors=COLOURS.get(name, f"C{k}"), linewidths=0.9)
            p.set_title(f"echo {echo + 1}, {v.label} ({off:+.1f} mm)", fontsize=9)
    axs[0, 0].legend(handles=[Line2D([], [], color=COLOURS.get(n, f"C{k}"), label=n)
                              for k, n in enumerate(fields)]
                     + [Line2D([], [], color=PATCH_COLOUR, ls="--", label="patch")],
                     loc="upper right", fontsize=7)
    fig.suptitle(title or "surface outlines (φ = 0)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=80)
    plt.close()
    return path
