"""Work item 3 of docs/plans/patch-outside-in.md: what the τ candidates share.
The domain Ω, the distance to the surface (D0's closest points), the
three-point stencils as sparse matrices, the continuation of a field two
voxels outside the surface, and the τ file.

Conventions (the plan's "Conventions and inputs" and "Step 2"): τ in mm, 0 on
the surface, negative in tissue; depth = −τ. A τ file (tau.nii.gz; R1 and R2:
fraction.nii.gz) is float32 on the box's grid, NaN outside the domain. Ω is
the voxels inside the surface (φ > 0) whose distance to the surface mesh is at
most 5 mm. Nothing is imposed at Ω's far edge or at the box's faces.

A surface is read from a candidate's directory of item 2 (field.nii.gz and
surface_step-NNN.surf.gii, patch_surface_lib).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import scipy.sparse as sp
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import patch_lib as PL
import patch_surface_lib as SL
from baillarger.mesh import marching_tetrahedra
from baillarger.surface_remesh import closest_on

#: Ω's depth (mm)
OMEGA_MM = 5.0
#: closest_on's candidate faces
K_FACES = 24
TAU = "tau.nii.gz"
FRACTION = "fraction.nii.gz"


# ------------------------------------------------------------------ the surface

@dataclass
class Surf:
    """A surface for τ: its field φ on the grid, its mesh (vertices in box
    voxels and in "mm"), and the map from box voxels to that mm frame."""

    phi: np.ndarray
    V_vox: np.ndarray
    V_mm: np.ndarray
    F: np.ndarray
    to_mm_A: np.ndarray   # 3x3: mm = A @ vox + b
    to_mm_b: np.ndarray
    tree: cKDTree | None = None

    def to_mm(self, ijk: np.ndarray) -> np.ndarray:
        return np.asarray(ijk, np.float64) @ self.to_mm_A.T + self.to_mm_b

    def to_vox(self, xyz: np.ndarray) -> np.ndarray:
        Ai = np.linalg.inv(self.to_mm_A)
        return (np.asarray(xyz, np.float64) - self.to_mm_b) @ Ai.T

    def closest(self, ijk: np.ndarray, k: int = K_FACES) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Closest points (mm), distances (mm) and faces for box voxel
        coordinates ijk (n, 3)."""
        if self.tree is None:
            self.tree = cKDTree(self.V_mm[self.F].mean(1))
        P = self.to_mm(np.asarray(ijk, np.float64).reshape(-1, 3))
        if k == K_FACES:
            return closest_on(self.V_mm, self.F, P, k=k, tree=self.tree)
        return closest_on(self.V_mm, self.F, P, k=k)


def load_surface(cand_dir: Path, box: PL.PatchBox) -> Surf:
    """The surface of a candidate's directory (item 2) on the box."""
    phi = SL.read_field(cand_dir)
    s = SL.read_surface(cand_dir, box)
    A = box.affine[:3, :3].astype(np.float64)
    return Surf(phi, s.V_vox, s.V_mm, s.F, A, box.affine[:3, 3].astype(np.float64))


def synthetic_surface(phi: np.ndarray, vox: np.ndarray) -> Surf:
    """A surface of a field of the code checks (plane, sphere): the mesh of φ
    at 0, with mm = voxel × vox (no affine)."""
    V, F = marching_tetrahedra(np.asarray(phi, np.float64), 0.0)
    A = np.diag(np.asarray(vox, np.float64))
    return Surf(np.asarray(phi, np.float32), V, V @ A.T, np.asarray(F, np.int64), A, np.zeros(3))


# ------------------------------------------------------------------ Ω

@dataclass
class Omega:
    """Ω on a box grid. mask (box shape, bool); idx (box shape, int64: the
    unknown's number, −1 outside Ω); ijk (n, 3) its voxels, in idx order; d0
    (n,) the distance to the surface (mm, D0's depth); Q (n, 3) the closest
    points (mm); g (n, 3) ĝ_D0, the unit vector from the voxel centre to its
    closest point (the direction in which τ rises), in box-voxel axes; face
    (n,) the closest face."""

    mask: np.ndarray
    idx: np.ndarray
    ijk: np.ndarray
    d0: np.ndarray
    Q: np.ndarray
    g: np.ndarray
    face: np.ndarray

    @property
    def n(self) -> int:
        return int(self.ijk.shape[0])

    def to_grid(self, x: np.ndarray, fill: float = np.nan) -> np.ndarray:
        """Values per unknown (n, ...) on the box grid, fill outside Ω."""
        out = np.full(self.mask.shape + x.shape[1:], fill, np.float64)
        out[self.mask] = x
        return out


def omega(surf: Surf, vox: np.ndarray, depth_mm: float = OMEGA_MM) -> Omega:
    """Ω: φ > 0 and distance to the mesh <= depth_mm. The exact distance
    (closest_on) is taken at the voxels whose Euclidean distance to the
    nearest outside voxel centre, less one voxel, is within depth_mm (it is an
    upper bound on the distance to the mesh plus one voxel)."""
    inside = surf.phi > 0
    edt = ndi.distance_transform_edt(inside, sampling=vox)
    cand = inside & (edt - float(np.max(vox)) <= depth_mm)
    ijk = np.argwhere(cand)
    Q, d, face = surf.closest(ijk)
    keep = d <= depth_mm
    ijk, Q, d, face = ijk[keep], Q[keep], d[keep], face[keep]
    mask = np.zeros(surf.phi.shape, bool)
    mask[tuple(ijk.T)] = True
    # the numbering follows the grid's C order
    order = np.ravel_multi_index(tuple(ijk.T), mask.shape).argsort()
    ijk, Q, d, face = ijk[order], Q[order], d[order], face[order]
    idx = -np.ones(mask.shape, np.int64)
    idx[tuple(ijk.T)] = np.arange(len(ijk))
    # ĝ_D0 in box-voxel axes: (Q − x) mapped back by the inverse affine, made unit in mm
    dv = surf.to_vox(Q) - ijk
    dmm = dv * np.asarray(vox)
    nrm = np.linalg.norm(dmm, axis=1, keepdims=True)
    g = np.divide(dmm, nrm, out=np.zeros_like(dmm), where=nrm > 0)
    return Omega(mask, idx, ijk.astype(np.int64), d, Q, g, face)


# ------------------------------------------------------------------ stencils as matrices

@dataclass
class Stencil:
    """d f / d x_axis at Ω's voxels as D @ f + c * f_surface, f the values
    at Ω's unknowns. valid: the rows (unknowns) that have a derivative along
    the axis (kind < 4); kind as patch_lib.Derivative."""

    D: sp.csr_matrix
    c: np.ndarray
    valid: np.ndarray
    kind: np.ndarray


def three_point_matrix(phi: np.ndarray, om: Omega, axis: int, h: float) -> Stencil:
    """The plan's three-point derivative along axis as a sparse matrix over
    Ω's unknowns (patch_lib.three_point with the domain Ω)."""
    d = PL.three_point(phi, om.mask, axis, h)
    ijk = om.ijk
    n = om.n
    rows, cols, vals = [], [], []
    me = np.arange(n)
    w0 = d.w0[tuple(ijk.T)]
    rows.append(me)
    cols.append(me)
    vals.append(w0)
    for s, w in ((-1, d.wm), (1, d.wp)):
        nb = ijk.copy()
        nb[:, axis] += s
        ok = (nb[:, axis] >= 0) & (nb[:, axis] < phi.shape[axis])
        wv = np.where(ok, w[tuple(np.clip(ijk, 0, None).T)], 0.0)
        nb_c = np.clip(nb, 0, np.array(phi.shape) - 1)
        j = om.idx[tuple(nb_c.T)]
        use = ok & (wv != 0)
        if np.any(use & (j < 0)):
            raise AssertionError("a stencil weight on a voxel outside Ω")
        rows.append(me[use])
        cols.append(j[use])
        vals.append(wv[use])
    D = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    kind = d.kind[tuple(ijk.T)]
    return Stencil(D, d.wc[tuple(ijk.T)], kind < 4, kind)


def gradient_matrices(phi: np.ndarray, om: Omega, vox: np.ndarray) -> list[Stencil]:
    """The three axes' stencils (box-voxel axes; h the voxel size of each)."""
    return [three_point_matrix(phi, om, a, float(vox[a])) for a in range(3)]


def gradient(f: np.ndarray, st: list[Stencil], surface_value: float = 0.0) -> np.ndarray:
    """∇f (n, 3) at Ω's unknowns (mm⁻¹ units of f); NaN where an axis has no
    derivative."""
    g = np.stack([s.D @ f + s.c * surface_value for s in st], 1)
    for a, s in enumerate(st):
        g[~s.valid, a] = np.nan
    return g


def split(A: sp.spmatrix, fixed: np.ndarray, values: np.ndarray) -> tuple[sp.csr_matrix, np.ndarray]:
    """A x with the unknowns `fixed` set to values: (A over the free columns,
    the constant A[:, fixed] @ values). Free unknowns keep their order."""
    A = sp.csc_matrix(A)
    free = ~fixed
    return sp.csr_matrix(A[:, free]), np.asarray(A[:, fixed] @ values[fixed]).ravel()


# ------------------------------------------------------------------ continuation outside the surface

def continue_outside(tau: np.ndarray, surf: Surf, om: Omega, nvox: int = 2) -> np.ndarray:
    """τ on the grid (NaN outside Ω) continued to the voxels outside the
    surface (φ <= 0) within nvox voxels of Ω (6-connected steps) as + the
    distance to the surface, for the columns' gradient only."""
    out = np.array(tau, np.float64)
    near = ndi.binary_dilation(om.mask, iterations=nvox) & (surf.phi <= 0)
    ijk = np.argwhere(near)
    if len(ijk):
        _, d, _ = surf.closest(ijk)
        out[tuple(ijk.T)] = d
    return out


def continue_nearest(f: np.ndarray, domain: np.ndarray, nvox: int = 2) -> np.ndarray:
    """f continued by its nearest value in domain to the voxels within nvox
    voxels of it (6-connected steps) — the fractions of R1 and R2."""
    out = np.array(f, np.float64)
    near = ndi.binary_dilation(domain, iterations=nvox) & ~domain
    _, ind = ndi.distance_transform_edt(~domain, return_indices=True)
    src = tuple(ind[:, near])
    out[near] = f[src]
    return out


# ------------------------------------------------------------------ the τ file

def write_field(out: Path, name: str, values_grid: np.ndarray, box: PL.PatchBox) -> Path:
    """A τ or fraction file: float32 on the box's grid, NaN outside the domain."""
    return box.save(Path(out) / name, np.asarray(values_grid, np.float32))


def read_field(out: Path, name: str = TAU) -> np.ndarray:
    return PL.load_nifti(Path(out) / name)


# ------------------------------------------------------------------ the data normal

#: the cortex label is dilated by this for orient (mm; the column top stage's value)
DILATE_MM = 0.48


def orient_variant(dilate_mm: float = DILATE_MM, omega: bool = False) -> tuple[str, str]:
    """(candidate-name suffix, cache file name) of a data-normal variant:
    the default dilation DILATE_MM → ("", "orient.npz"); another dilation d →
    ("-w<10 d>", "orient-dil<d>mm.npz"), e.g. 1.2 → "-w12"; the tissue of Ω as
    the mask (no label) → ("-wO", "orient-wO.npz"; that cache depends on the
    surface, so it lives beside the surface's candidates)."""
    if omega:
        return "-wO", "orient-wO.npz"
    if abs(dilate_mm - DILATE_MM) < 1e-9:
        return "", "orient.npz"
    return f"-w{dilate_mm * 10:g}", f"orient-dil{dilate_mm:g}mm.npz"


def data_normal(box: PL.PatchBox, noise_path: Path, cache: Path | None = None, dilate_mm: float = DILATE_MM,
                mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """n̂ (box, 3; unit, box-voxel axes, sign arbitrary) and its coherence c
    (box) from orient.orient_arrays on the box with a mask, then
    streamlines.eigen. The mask: the cortex label dilated by dilate_mm
    (default DILATE_MM), or `mask` when given (for the tissue of Ω: no label
    enters). Where orient gives no value (the tensor is NaN), n̂ = 0 and c = 0
    (the metric is then the identity, the alignment term absent). With cache,
    read from / written to that .npz (written atomically)."""
    if cache is not None and Path(cache).exists():
        z = np.load(cache)
        return z["n"], z["c"]
    from baillarger import orient as O
    from baillarger.orient_noise import read_noise
    from baillarger.streamlines import eigen

    if mask is None:
        dc = ndi.distance_transform_edt(~box.cortex, sampling=box.vox)
        ctx = dc <= dilate_mm + 1e-6
    else:
        ctx = np.asarray(mask, bool)
    res = O.orient_arrays(box.echoes.astype(np.float64), ctx, read_noise(noise_path), box.vox)
    T = np.asarray(res["tensor"], np.float64)
    bad = ~np.all(np.isfinite(T), axis=0)
    n, c = eigen(np.nan_to_num(T))
    n = np.where(bad[..., None], 0.0, n).astype(np.float32)
    c = np.where(bad, 0.0, c).astype(np.float32)
    if cache is not None:
        import os

        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(cache).with_name(f"{Path(cache).stem}.tmp-{os.getpid()}.npz")
        np.savez(tmp, n=n, c=c, mask=ctx, dilate_mm=np.nan if mask is not None else dilate_mm)
        os.replace(tmp, cache)
    return n, c


#: bins of the signed distance from the WM-label face (mm; + inside WM), for
#: tables only: the label bins the voxels and enters no term
WM_FACE_BINS = (-np.inf, -1.0, -0.48, -0.24, 0.0, 0.24, 0.48, 0.72, 1.2, np.inf)


def wm_face_distance(box: PL.PatchBox) -> np.ndarray:
    """Signed distance (mm) of each voxel centre from the WM label's face:
    the distance to the nearest voxel centre of the other class (WM / not WM)
    minus half the mean voxel size; + inside WM, − outside."""
    h = 0.5 * float(np.mean(box.vox))
    wm = np.asarray(box.wm, bool)
    out_ = ndi.distance_transform_edt(~wm, sampling=box.vox) - h
    in_ = ndi.distance_transform_edt(wm, sampling=box.vox) - h
    d: np.ndarray = np.where(wm, in_, -out_)
    return d


def wm_face_bin_labels() -> list[str]:
    b = WM_FACE_BINS
    return [f"{b[i]:g} … {b[i + 1]:g}" for i in range(len(b) - 1)]


# ------------------------------------------------------------------ the level-line figure

def tau_unit(name: str) -> str:
    """The unit of a τ candidate's values in figure labels: "mm" for D0 (τ is
    minus the distance to the surface), "a.u." (arbitrary units) for every other
    τ, whose scale is only pulled toward mm or set by a speed."""
    return "mm" if name == "D0" else "a.u."


def tau_axis_label(name: str) -> str:
    """An axis of −τ (depth rising inward) for candidate name."""
    return "depth −τ (mm)" if tau_unit(name) == "mm" else "−τ (a.u.)"


def level_figure(box: PL.PatchBox, taus: dict[str, np.ndarray], phi: np.ndarray, path: Path,
                 step: float = 0.25, top: float = 5.0, echo: int = 1, title: str = "",
                 levels: np.ndarray | None = None, patch: np.ndarray | None = None) -> Path:
    """Level lines of each field in taus (columns: the fields; rows: the
    patch_surface_lib.VIEW_PLANES) over one echo (0-based; default echo 2),
    zoomed to the patch plus VIEW_MARGIN_MM, with the surface φ = 0 in cyan
    and the patch outline (yellow dashed; patch: the mask on box's grid,
    default the crop set's patch.nii.gz). Depth fields (τ ≤ 0): lines at −τ =
    step, 2 step, ... top (in the field's own units); fractions: pass levels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pm = PL.patch_mask(box) if patch is None else patch
    lv = levels if levels is not None else -np.arange(step, top + 1e-9, step)[::-1]
    nc = len(taus)
    planes = SL.view_planes(box, pm)[0]
    fig, axs = plt.subplots(len(planes), nc, figsize=(5.5 * nc, 5.5 * len(planes)), squeeze=False)
    for col, (name, tau) in enumerate(taus.items()):
        for r, v in enumerate(planes):
            p = axs[r, col]
            SL.draw_plane(p, v, box.echoes[echo], pm)
            f = tau[v.t]
            if np.isfinite(f).any():
                p.contour(v.X, v.Y, np.where(np.isfinite(f), f, np.nan).T, lv, cmap="turbo", linewidths=0.7)
            pf = phi[v.t]
            if (pf > 0).any() and (pf <= 0).any():
                p.contour(v.X, v.Y, pf.T, [0.0], colors="cyan", linewidths=0.9)
            p.set_title(f"{name}: echo {echo + 1}, {v.label}", fontsize=9)
    fig.suptitle(title or f"τ level lines every {step} (a.u.), surface cyan, patch yellow", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=70)
    plt.close()
    return path


def L_CENTRE(ax: int) -> int:
    return int(PL.CENTRE[ax])
