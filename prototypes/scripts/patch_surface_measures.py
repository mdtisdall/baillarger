"""Work item 2 of docs/plans/patch-outside-in.md: the views and measures of
the surface candidates ("Step 1", "Views and measures for the surface").

    patch_surface_measures.py ITEM1_DIR ITEM2_DIR OUT_DIR

ITEM1_DIR/B: the crop set of box B (patch_lib.load_box) with patch.nii.gz;
ITEM2_DIR/B/<candidate>/: field.nii.gz and surface_step-NNN.surf.gii of a
candidate (patch_surface_lib.STEPS), ITEM2_DIR/B/m-echo1.nii.gz: S1's echo-1
medium fraction. B is "box" and "large". A candidate that is missing is
skipped and listed under "Missing".

Writes OUT_DIR/measures.json, OUT_DIR/measures.md (tables only),
OUT_DIR/run.json, OUT_DIR/<B>/*.npz (per-vertex arrays) and
OUT_DIR/figures/*.png.

Readings of the plan, stated here because the plan leaves them open:
- The disc's vertices are the unique mesh vertices of Disc.orig (the split
  copies of geodesic_patch counted once). Every per-vertex measure is over
  them.
- Edge profile. Position s (mm) along the unit vertex normal n (into the
  tissue): x + s n, s = -1, -0.96, ..., +1 (51 steps), trilinear
  (patch_lib.sample, NaN beyond the grid). A vertex is used if m-echo1 > 0.5
  at every step with -0.6 <= s <= -0.16 (NaN fails). Plateaus: medians over
  s <= -0.6 (outside) and s >= +0.6 (inside). The pooled profile: the median
  over the used vertices at each s, then scaled as (p - p_out) / (p_in -
  p_out) with its own plateaus (so 0 outside, 1 inside, whatever the sign of
  the contrast). A level's offset is the first crossing of that level met
  scanning s upward from -1 (from the outside), linearly interpolated; NaN
  if none. Width 10-90 % = s(0.9) - s(0.1), both first crossings from the
  outside. Each vertex's own profile is scaled by its own plateaus; its
  half-level offset is the same first crossing from the outside (NaN where
  the plateaus are equal or no crossing; their count is reported).
- Offset from S0: at each disc vertex p of the candidate, the distance to
  S0's mesh (closest_on), signed + where phi0(p) > 0 (trilinear; p inside
  S0's tissue: the candidate lies deeper than S0), - where phi0(p) <= 0.
- Disagreement map: at each S0 disc vertex q, each candidate c's offset is
  closest_on(c's mesh, q) signed so that + means c deeper than S0, i.e.
  - sign(phi_c(q)) (q inside c's tissue means c lies outward of q). S0's
  own offset is 0 and is included in max - min ("spread"); the spread
  without S0 is also written (npz, and its count).
- Roughness: per disc vertex, the mean over its 1-ring neighbours (whole
  mesh, mesh_checks.vertex_neighbours) of the angle between the unit
  vertex normals (mesh_checks.vertex_normals); median and 90th percentile
  over the disc vertices. check_mesh on the whole mesh, default fold_cos.
- Self-consistency (S1-echo1 vs S1-echoes123, S3-echoes23 vs S3-echoes123, S3c-echoes23 vs S3c-echoes123)
  and box vs large: the offset of the second surface from the first, at the
  first's disc vertices p: closest_on(second mesh, p), signed + where the
  second lies deeper (- sign(phi_second(p)); the large field is sampled at
  the large box's voxel coordinates of p).
- Maps: the disc vertices projected on the two principal axes of S0's disc
  vertices in the same box (its centroid at 0), so the panels of one box
  share axes; colour range fixed at +-0.48 mm (3 voxels), values beyond it
  are clipped in the colour only.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import patch_lib as PL
import patch_surface_lib as SL
from baillarger.mesh_checks import check_mesh, vertex_neighbours
from baillarger.surface_remesh import closest_on

BOXES = ("box", "large")
CANDIDATES = tuple(SL.STEPS)
#: profile: positions along the normal (mm)
S = np.round(np.arange(-25, 26) * 0.04, 10)
#: the far-bank test: m-echo1 > M_LEVEL over this s range (mm)
FAR_BANK = (-0.6, -0.16)
M_LEVEL = 0.5
#: plateaus: s <= -PLATEAU and s >= PLATEAU
PLATEAU = 0.6
PCT = (1, 5, 25, 50, 75, 95, 99)
OFFSETS_MM = (-3.0, -1.5, 0.0, 1.5, 3.0)
SPREAD_LIMIT = 0.16
MAP_RANGE = 0.48
PAIRS = (("S1-echo1", "S1-echoes123"), ("S3-echoes23", "S3-echoes123"), ("S3c-echoes23", "S3c-echoes123"))
TOL = 1e-9


def pct(x: np.ndarray) -> dict[str, Any]:
    x = np.asarray(x, np.float64)
    f = x[np.isfinite(x)]
    out: dict[str, Any] = {"n": int(x.size), "nan": int(x.size - f.size)}
    if f.size:
        out.update({f"p{p}": round(float(v), 4) for p, v in zip(PCT, np.percentile(f, PCT), strict=True)})
    return out


def first_crossing(prof: np.ndarray, level: float) -> np.ndarray:
    """The first s (scanning upward from -1) where prof (n, len(S)) reaches
    level from below, linearly interpolated; NaN if none."""
    p = np.atleast_2d(prof)
    a, b = p[:, :-1], p[:, 1:]
    with np.errstate(invalid="ignore"):
        hit = (a < level) & (b >= level)
    any_ = hit.any(1)
    j = np.argmax(hit, 1)
    r = np.arange(len(p))
    pa, pb = a[r, j], b[r, j]
    with np.errstate(invalid="ignore", divide="ignore"):
        t = (level - pa) / (pb - pa)
    s = S[j] + t * (S[j + 1] - S[j])
    out: np.ndarray = np.where(any_, s, np.nan)
    return out


def scaled(prof: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """prof (n, len(S)) scaled between its plateaus; and the plateaus."""
    lo = np.nanmedian(prof[:, S <= -PLATEAU + TOL], 1)
    hi = np.nanmedian(prof[:, S >= PLATEAU - TOL], 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        sc = (prof - lo[:, None]) / (hi - lo)[:, None]
    sc[~np.isfinite(sc)] = np.nan
    return sc, lo, hi


def edge_profile(box: PL.PatchBox, s: SL.Surface, dv: np.ndarray, m1: np.ndarray | None) -> dict[str, Any]:
    n = s.normals[dv]
    pts = s.V_mm[dv][:, None, :] + S[None, :, None] * n[:, None, :]
    vox = box.to_vox(pts)
    res: dict[str, Any] = {}
    arrays: dict[str, np.ndarray] = {}
    if m1 is None:
        used = np.ones(len(dv), bool)
        res["Note"] = "m-echo1 missing: every disc vertex used"
    else:
        mm = PL.sample(m1, vox)
        sel = (S >= FAR_BANK[0] - TOL) & (S <= FAR_BANK[1] + TOL)
        with np.errstate(invalid="ignore"):
            used = (mm[:, sel] > M_LEVEL).all(1)
    res["DiscVertices"] = int(len(dv))
    res["Used"] = int(used.sum())
    res["ShareUsed"] = round(float(used.mean()), 4)
    arrays["used"] = used
    for e in (0, 1):
        prof = PL.sample(box.echoes[e], vox)
        arrays[f"profile_echo{e + 1}"] = prof.astype(np.float32)
        r: dict[str, Any] = {}
        if used.any():
            pooled = np.nanmedian(prof[used], 0)
            sc, lo, hi = scaled(pooled[None])
            h = first_crossing(sc, 0.5)[0]
            w10 = first_crossing(sc, 0.1)[0]
            w90 = first_crossing(sc, 0.9)[0]
            r.update(PooledOutside=round(float(lo[0]), 2), PooledInside=round(float(hi[0]), 2),
                     PooledHalfOffset=round(float(h), 4), Pooled10=round(float(w10), 4),
                     Pooled90=round(float(w90), 4), PooledWidth10to90=round(float(w90 - w10), 4))
            arrays[f"pooled_echo{e + 1}"] = pooled
            arrays[f"pooled_scaled_echo{e + 1}"] = sc[0]
        own = np.full(len(dv), np.nan)
        sc_v, _, _ = scaled(prof[used])
        own[used] = first_crossing(sc_v, 0.5)
        arrays[f"half_offset_echo{e + 1}"] = own
        r["VertexHalfOffset"] = pct(own[used])
        res[f"echo{e + 1}"] = r
    return {"table": res, "arrays": arrays}


def roughness(s: SL.Surface, dv: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    N = s.normals
    ptr, nbr = vertex_neighbours(np.ascontiguousarray(s.F, np.int64), len(s.V_mm))
    cnt = ptr[dv + 1] - ptr[dv]
    rows = np.repeat(np.arange(len(dv)), cnt)
    idx = np.concatenate([nbr[ptr[v]:ptr[v + 1]] for v in dv]) if len(dv) else np.zeros(0, np.int64)
    cos = np.clip((N[dv][rows] * N[idx]).sum(1), -1, 1)
    ang = np.degrees(np.arccos(cos))
    mean = np.bincount(rows, ang, minlength=len(dv)) / np.maximum(cnt, 1)
    mean[cnt == 0] = np.nan
    return {"MedianDeg": round(float(np.nanmedian(mean)), 3),
            "P90Deg": round(float(np.nanpercentile(mean, 90)), 3)}, mean


def signed_to(target: SL.Surface, P_mm: np.ndarray, phi_at_P: np.ndarray, deeper_if_inside: bool) -> np.ndarray:
    """Distance from P to target's mesh, signed. deeper_if_inside: + where
    phi_at_P > 0 (P is the moving surface, phi the reference's);
    else + where phi_at_P <= 0 (P on the reference, phi the target's)."""
    _, dist, _ = closest_on(target.V_mm, target.F, P_mm)
    sg = np.sign(phi_at_P) if deeper_if_inside else -np.sign(phi_at_P)
    sg = np.where(phi_at_P == 0, 1.0, sg)
    out: np.ndarray = dist * sg
    return out


def pca_axes(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    return c, vt[:2]


def map_figure(panels: dict[str, tuple[np.ndarray, np.ndarray]], basis: tuple[np.ndarray, np.ndarray],
               path: Path, title: str, label: str, vmin: float = -MAP_RANGE, vmax: float = MAP_RANGE,
               cmap: str = "RdBu_r") -> None:
    if not panels:
        return
    n = len(panels)
    fig, axs = plt.subplots(1, n, figsize=(5 * n + 1, 5), squeeze=False)
    c, ax2 = basis
    sc = None
    for a, (name, (P, v)) in zip(axs[0], panels.items(), strict=True):
        xy = (P - c) @ ax2.T
        sc = a.scatter(xy[:, 0], xy[:, 1], c=v, s=1.5, cmap=cmap, vmin=vmin, vmax=vmax, linewidths=0)
        a.set_aspect("equal")
        a.set_title(name, fontsize=10)
        a.set_xlabel("PC1 of S0's disc (mm)")
        a.set_ylabel("PC2 (mm)")
    if sc is not None:
        fig.colorbar(sc, ax=axs[0].tolist(), label=label, shrink=0.8)
    fig.suptitle(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def profile_figure(prof: dict[str, dict[str, np.ndarray]], path: Path, title: str) -> None:
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    for e in (0, 1):
        for name, arr in prof.items():
            col = SL.COLOURS.get(name, "k")
            col = {"yellow": "goldenrod", "cyan": "deepskyblue", "lime": "green"}.get(col, col)
            if f"pooled_echo{e + 1}" in arr:
                axs[0, e].plot(S, arr[f"pooled_echo{e + 1}"], color=col, label=name)
                axs[1, e].plot(S, arr[f"pooled_scaled_echo{e + 1}"], color=col, label=name)
        axs[0, e].set_title(f"echo {e + 1}: pooled median profile")
        axs[1, e].set_title(f"echo {e + 1}: scaled between its plateaus")
        for r in (0, 1):
            axs[r, e].axvline(0, color="grey", lw=0.5)
            axs[r, e].set_xlabel("s along the normal (mm; - outside, + tissue)")
        for y in (0.1, 0.5, 0.9):
            axs[1, e].axhline(y, color="grey", lw=0.5, ls=":")
        axs[0, e].legend(fontsize=8)
    fig.suptitle(title)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def find_candidates(d: Path) -> tuple[list[str], list[str]]:
    have, miss = [], []
    for c in CANDIDATES:
        cd = d / c
        if (cd / SL.FIELD).exists() and len(list(cd.glob("surface_step-*.surf.gii"))) == 1:
            have.append(c)
        else:
            miss.append(c)
    return have, miss


def main(item1: Path, item2: Path, out: Path) -> None:
    run = PL.Run(out, dict(Profile_s=[float(S[0]), float(S[-1]), 0.04], FarBank=FAR_BANK, MLevel=M_LEVEL,
                           Plateau=PLATEAU, Percentiles=PCT, OutlineOffsetsMm=OFFSETS_MM,
                           SpreadLimitMm=SPREAD_LIMIT, MapRangeMm=MAP_RANGE, DiscMm=SL.DISC_MM))
    figs = out / "figures"
    M: dict[str, Any] = {"Missing": {}, "Boxes": {}, "Seconds": {}}
    loaded: dict[str, dict[str, Any]] = {}
    for B in BOXES:
        t0 = time.time()
        have, miss = find_candidates(item2 / B)
        M["Missing"][B] = miss
        if not have or not (item1 / B).exists():
            run.note(f"{B}: no candidates (missing {miss})")
            continue
        box = PL.load_box(item1 / B)
        patch = PL.patch_mask(box)
        m1p = item2 / B / "m-echo1.nii.gz"
        m1 = PL.load_nifti(m1p) if m1p.exists() else None
        if m1 is None:
            run.note(f"{B}: m-echo1 missing; the edge profile uses every disc vertex")
        surf, fields, discs, dvs = {}, {}, {}, {}
        R: dict[str, Any] = {"Candidates": {}, "PatchVoxels": int(patch.sum())}
        npz: dict[str, np.ndarray] = {}
        profs: dict[str, dict[str, np.ndarray]] = {}
        for c in have:
            tc = time.time()
            s = SL.read_surface(item2 / B / c, box)
            phi = SL.read_field(item2 / B / c)
            d = SL.disc(s, box)
            dv = np.unique(d.orig)
            surf[c], fields[c], discs[c], dvs[c] = s, phi, d, dv
            r: dict[str, Any] = {"MeshVertices": len(s.V_mm), "MeshFaces": len(s.F),
                                 "DiscVertices": int(len(dv)), "DiscFaces": int(d.face_in.sum()),
                                 "DiscShare": round(SL.disc_share(s, d, box, patch), 4)}
            ep = edge_profile(box, s, dv, m1)
            r["EdgeProfile"] = ep["table"]
            profs[c] = ep["arrays"]
            for k, v in ep["arrays"].items():
                npz[f"{c}/{k}"] = v
            rough, rv = roughness(s, dv)
            r["Roughness"] = rough
            npz[f"{c}/roughness_deg"] = rv
            npz[f"{c}/disc_vertex"] = dv
            npz[f"{c}/disc_mm"] = s.V_mm[dv]
            chk = check_mesh(s.V_mm, s.F)
            r["CheckMesh"] = dict(intersecting_pairs=chk.intersecting_pairs,
                                  vertex_fold_pairs=chk.vertex_fold_pairs,
                                  edge_fold_pairs=chk.edge_fold_pairs)
            r["Seconds"] = round(time.time() - tc, 1)
            R["Candidates"][c] = r
            run.note(f"{B} {c}: disc {len(dv)} v, share {r['DiscShare']}, used {ep['table']['ShareUsed']}, "
                     f"{r['Seconds']} s")

        # offsets from S0
        basis = pca_axes(surf["S0"].V_mm[dvs["S0"]]) if "S0" in surf else pca_axes(
            surf[have[0]].V_mm[dvs[have[0]]])
        if "S0" in surf:
            s0 = surf["S0"]
            off_panels = {}
            for c in have:
                if c == "S0":
                    continue
                P = surf[c].V_mm[dvs[c]]
                o = signed_to(s0, P, PL.sample(fields["S0"], surf[c].V_vox[dvs[c]]), True)
                R["Candidates"][c]["OffsetFromS0"] = pct(o)
                npz[f"{c}/offset_from_S0"] = o
                off_panels[c] = (P, o)
            map_figure(off_panels, basis, figs / f"{B}-offset-from-S0.png",
                       f"{B}: signed offset from S0 at each candidate's disc vertices (+ = deeper than S0)",
                       "offset (mm)")
            # disagreement at S0's disc vertices
            q = s0.V_mm[dvs["S0"]]
            cols = {"S0": np.zeros(len(q))}
            for c in have:
                if c == "S0":
                    continue
                phc = PL.sample(fields[c], s0.V_vox[dvs["S0"]])
                cols[c] = signed_to(surf[c], q, phc, False)
            A = np.stack(list(cols.values()), 1)
            spread = np.nanmax(A, 1) - np.nanmin(A, 1)
            npz["disagreement/S0_disc_mm"] = q
            npz["disagreement/candidates"] = np.array(list(cols))
            npz["disagreement/offsets"] = A
            npz["disagreement/spread"] = spread
            dis: dict[str, Any] = {"Candidates": list(cols), "Spread": pct(spread),
                                   "CountAbove": int((spread > SPREAD_LIMIT).sum()),
                                   "ShareAbove": round(float((spread > SPREAD_LIMIT).mean()), 4)}
            if A.shape[1] > 2:
                sp2 = np.nanmax(A[:, 1:], 1) - np.nanmin(A[:, 1:], 1)
                npz["disagreement/spread_without_S0"] = sp2
                dis["SpreadWithoutS0"] = pct(sp2)
                dis["CountAboveWithoutS0"] = int((sp2 > SPREAD_LIMIT).sum())
            dis["PerCandidateAtS0"] = {c: pct(cols[c]) for c in cols if c != "S0"}
            R["Disagreement"] = dis
            map_figure({"spread (max - min, S0 included)": (q, spread)}, basis,
                       figs / f"{B}-disagreement.png",
                       f"{B}: spread of the candidates' offsets at S0's disc vertices "
                       f"({dis['CountAbove']} above {SPREAD_LIMIT} mm)", "spread (mm)",
                       vmin=0.0, vmax=MAP_RANGE, cmap="viridis")

        # self-consistency within the box
        sc_tab: dict[str, Any] = {}
        sc_panels = {}
        for a, b in PAIRS:
            if a in surf and b in surf:
                P = surf[a].V_mm[dvs[a]]
                o = signed_to(surf[b], P, PL.sample(fields[b], surf[a].V_vox[dvs[a]]), False)
                sc_tab[f"{b} from {a}"] = pct(o)
                npz[f"self/{b}_from_{a}"] = o
                sc_panels[f"{b} from {a}"] = (P, o)
        R["SelfConsistency"] = sc_tab
        map_figure(sc_panels, basis, figs / f"{B}-self-consistency.png",
                   f"{B}: offset of the second variant from the first, at the first's disc (+ = deeper)",
                   "offset (mm)")

        profile_figure(profs, figs / f"{B}-edge-profiles.png", f"{B}: pooled edge profiles (used vertices)")
        for e in (0, 1):
            SL.outline_figure(box, fields, figs / f"{B}-outlines-echo{e + 1}.png", echo=e,
                              offsets_mm=OFFSETS_MM, title=f"{B}: surface outlines (φ = 0), echo {e + 1}")
        (out / B).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / B / "vertex_measures.npz", **npz)
        M["Boxes"][B] = R
        M["Seconds"][B] = round(time.time() - t0, 1)
        loaded[B] = {"box": box, "surf": surf, "fields": fields, "dvs": dvs, "basis": basis}
        del m1

    # box vs large
    if "box" in loaded and "large" in loaded:
        Lb, Ll = loaded["box"], loaded["large"]
        bl: dict[str, Any] = {}
        panels = {}
        npz2: dict[str, np.ndarray] = {}
        for c in CANDIDATES:
            if c in Lb["surf"] and c in Ll["surf"]:
                P = Lb["surf"][c].V_mm[Lb["dvs"][c]]
                ph = PL.sample(Ll["fields"][c], Ll["box"].to_vox(P))
                o = signed_to(Ll["surf"][c], P, ph, False)
                bl[c] = pct(o)
                npz2[c] = o
                panels[c] = (P, o)
        M["BoxVsLarge"] = bl
        np.savez_compressed(out / "box_vs_large.npz", **npz2)
        map_figure(panels, Lb["basis"], figs / "box-vs-large.png",
                   "offset of the large box's surface from the box's, at the box's disc (+ = deeper)", "offset (mm)")

    (out / "measures.json").write_text(json.dumps(M, indent=1, default=PL._json))
    (out / "measures.md").write_text(markdown(M))
    run.count(Missing=M["Missing"])
    p = run.done()
    print(f"wrote {out / 'measures.json'}, {out / 'measures.md'}, {p}", flush=True)


def _row(cells: list[Any]) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _pct_cells(d: dict[str, Any]) -> list[Any]:
    return [d.get(f"p{p}", "") for p in PCT] + [d.get("n", ""), d.get("nan", "")]


def markdown(M: dict[str, Any]) -> str:
    L = ["# Surface measures (work item 2)", ""]
    L.append("Missing candidates: " + "; ".join(f"{b}: {', '.join(m) or 'none'}" for b, m in M["Missing"].items()))
    L.append("")
    ph = ["p" + str(p) for p in PCT] + ["n", "NaN"]
    for B, R in M["Boxes"].items():
        C = R["Candidates"]
        L += [f"## {B}", "", f"Patch voxels: {R['PatchVoxels']}", "", "### Disc, roughness, check_mesh", ""]
        L.append(_row(["candidate", "mesh V", "disc V", "disc share", "rough median °", "rough p90 °",
                       "intersecting pairs", "vertex-fold pairs", "edge-fold pairs"]))
        L.append(_row(["---"] * 9))
        for c, r in C.items():
            k = r["CheckMesh"]
            L.append(_row([c, r["MeshVertices"], r["DiscVertices"], r["DiscShare"], r["Roughness"]["MedianDeg"],
                           r["Roughness"]["P90Deg"], k["intersecting_pairs"], k["vertex_fold_pairs"],
                           k["edge_fold_pairs"]]))
        L += ["", "### Edge profile (s in mm, + into tissue)", ""]
        L.append(_row(["candidate", "echo", "share used", "plateau out", "plateau in", "pooled half",
                       "pooled 10-90 width", "vertex half p5", "p25", "p50", "p75", "p95", "NaN"]))
        L.append(_row(["---"] * 13))
        for c, r in C.items():
            ep = r["EdgeProfile"]
            for e in ("echo1", "echo2"):
                x = ep[e]
                v = x["VertexHalfOffset"]
                L.append(_row([c, e, ep["ShareUsed"], x.get("PooledOutside", ""), x.get("PooledInside", ""),
                               x.get("PooledHalfOffset", ""), x.get("PooledWidth10to90", ""),
                               v.get("p5", ""), v.get("p25", ""), v.get("p50", ""), v.get("p75", ""),
                               v.get("p95", ""), v.get("nan", "")]))
        L += ["", "### Signed offset from S0 (mm, + = deeper than S0)", ""]
        L.append(_row(["candidate"] + ph))
        L.append(_row(["---"] * (len(ph) + 1)))
        for c, r in C.items():
            if "OffsetFromS0" in r:
                L.append(_row([c] + _pct_cells(r["OffsetFromS0"])))
        if "Disagreement" in R:
            D = R["Disagreement"]
            L += ["", "### Disagreement at S0's disc vertices (mm)", ""]
            L.append(_row(["measure"] + ph))
            L.append(_row(["---"] * (len(ph) + 1)))
            L.append(_row(["spread, S0 included"] + _pct_cells(D["Spread"])))
            if "SpreadWithoutS0" in D:
                L.append(_row(["spread, S0 left out"] + _pct_cells(D["SpreadWithoutS0"])))
            for c, v in D["PerCandidateAtS0"].items():
                L.append(_row([f"{c} at S0's vertices"] + _pct_cells(v)))
            L += ["", f"S0 disc vertices with spread > {SPREAD_LIMIT} mm: {D['CountAbove']} "
                      f"({D['ShareAbove']}); S0 left out: {D.get('CountAboveWithoutS0', '')}"]
        if R.get("SelfConsistency"):
            L += ["", "### Self-consistency (mm, + = second deeper)", ""]
            L.append(_row(["pair"] + ph))
            L.append(_row(["---"] * (len(ph) + 1)))
            for k, v in R["SelfConsistency"].items():
                L.append(_row([k] + _pct_cells(v)))
        L.append("")
    if M.get("BoxVsLarge"):
        L += ["## Large box from box (mm, + = large deeper), at the box's disc", ""]
        L.append(_row(["candidate"] + ph))
        L.append(_row(["---"] * (len(ph) + 1)))
        for c, v in M["BoxVsLarge"].items():
            L.append(_row([c] + _pct_cells(v)))
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
