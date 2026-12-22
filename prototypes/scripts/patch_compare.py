"""Work item 6 of docs/plans/patch-outside-in.md: two patches side by side. The
measures of the start fields and of D3, the two starts against each other, the
noise floor of D3's correction from single echoes, and the depth of the
contrast edge and of the dark band below the surface. No fit.

    patch_compare.py OUT_DIR SURF NOISE --patch NAME ITEM1 ITEM2 FIELDS ANGLES
        FIT_BOTH FIT_WO FIT_ECHO1 FIT_ECHO2 [--patch ...]

ITEM1/box, ITEM2/box/SURF, FIELDS/SURF/box/<cand> (CANDS, with columns/) and
FIELDS/SURF/measures/measures.json (patch_tau_measures.py). ANGLES:
patch_angles.py's output. The FITs: patch_d3.py runs (horizons.npz, run.json):
from D0 with both echoes, from D2a-wO with both, from D0 with echo 1 alone and
with echo 2 alone.

- Spreads, EV by band and the voxel guards: patch_d4_measures.field_record.
- The two starts: the angle between the gradients at the patch voxels, and
  the distance between the columns of the same vertex at u = 1, 2, 3 and at
  the contrast edge (patch_d3_rounds' definitions).
- Convergence: the area of the disc's triangles at u = 1, 2, 3 over their area
  at the surface.
- The noise floor. r_v(λ) is a fit's correction (patch_d3.py's horizons, its
  mean over the columns 0 at each level). r1, r2: echo 1 alone and echo 2
  alone; r12: both. By band of λ, over the columns and the band's levels:
  the SD of each, the SD of r1 − r2, that SD over √2 (the error of one
  single-echo correction if the two errors are independent and equal), and
  the correlation of r1 with r2, and of each with r12. "Repeats": the
  covariance of r1 and r2 over the mean of their variances. A structure that
  both echoes share and that is not a layer (a vessel) also repeats, so this
  is a floor from noise and not the whole error.
- Depth below the surface, in mm of path along the column from its first
  sample: the contrast edge (its entry step and offset) and the dark band
  (patch_tau_measures.darkest_band).

Writes OUT_DIR/compare.json, tables.md, noise-<patch>.png, depth-maps.png.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from scipy import stats
from scipy.spatial import Delaunay

import patch_d3_rounds as RD
import patch_d4_measures as DM
import patch_tau_measures as TM
from patch_d3_diag import BANDS

CANDS = ("D0", "D2a-wO", "D3-D0-e0.2-w2", "D3-wO-e0.2-w2")
PAIRS = (("start fields", "D0", "D2a-wO"), ("after one pass", "D3-D0-e0.2-w2", "D3-wO-e0.2-w2"))
MAP_LEVELS = (1.2, 2.0, 2.8)
STEP = 0.04


def corr(a: np.ndarray, b: np.ndarray) -> float:
    return round(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), 4)


def noise_floor(both: Path, e1: Path, e2: Path) -> tuple[dict[str, Any], dict[str, np.ndarray], np.ndarray]:
    r: dict[str, np.ndarray] = {}
    ref = None
    for k, p in (("both", both), ("echo1", e1), ("echo2", e2)):
        with np.load(p / "horizons.npz") as z:
            r[k], tau, vert = z["r"].astype(np.float64), z["tau"], z["vertex"]
        if ref is not None and not (np.array_equal(ref[0], vert) and np.allclose(ref[1], tau)):
            raise SystemExit(f"{p}: another set of columns or levels")
        ref = (vert, tau)
    assert ref is not None
    out: dict[str, Any] = {"MaxAbsLevelMean": {k: float(np.abs(v.mean(0)).max()) for k, v in r.items()}}
    for lo, hi in (*BANDS[:-1], (BANDS[0][0], BANDS[-2][1])):
        j = (ref[1] >= lo - 1e-9) & (ref[1] < hi - 1e-9)
        b, x, y = (r[k][:, j] for k in ("both", "echo1", "echo2"))
        d = x - y
        out[f"{lo:g}-{hi:g}"] = dict(
            SD_both=float(b.std()), SD_echo1=float(x.std()), SD_echo2=float(y.std()), SD_diff=float(d.std()),
            SD_diff_over_sqrt2=float(d.std() / np.sqrt(2)), AbsDiff_p50_p95=RD.pq(np.abs(d), (50, 95)),
            r_1_2=corr(x, y), r_1_both=corr(x, b), r_2_both=corr(y, b),
            Repeats=float(2 * ((x - x.mean()) * (y - y.mean())).mean() / (x.var() + y.var())))
    return out, r, ref[1]


def convergence(f: RD.Field) -> dict[str, Any]:
    """The area of the disc's triangles (Delaunay in the flat map, without the
    long slivers at its border) at u over their area at the first sample:
    the median, and the share below a tenth."""
    uv = np.asarray(f.z["uv"], np.float64)
    tri = Delaunay(uv).simplices

    def area(P: np.ndarray) -> np.ndarray:
        out: np.ndarray = 0.5 * np.linalg.norm(np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]]), axis=1)
        return out

    a0 = area(np.column_stack([uv, np.zeros(len(uv))]))
    keep = a0 < 4 * np.median(a0)
    out: dict[str, Any] = {}
    for uq in RD.US:
        with np.errstate(invalid="ignore", divide="ignore"):
            q = area(f.at(np.full(len(uv), uq))) / area(f.p[:, 0])
        q = q[keep & np.isfinite(q)]
        out[f"u{uq:g}"] = dict(Median=float(np.median(q)), ShareBelowTenth=float((q < 0.1).mean()), n=len(q))
    return out


def depths(d: Path, edges: Path) -> dict[str, np.ndarray]:
    with np.load(d / "columns" / "columns.npz") as z:
        cols = {k: z[k] for k in z.files}
    with np.load(edges) as z:
        off = z["edge_offset_mm"].astype(np.float64)
    edge = np.where(cols["wm_step"] >= 0, cols["wm_step"] * STEP + off, np.nan)
    band = TM.darkest_band(cols, np.zeros(int(cols["vertex"].max()) + 1))[2]
    return {"edge": edge, "band": band, **{k: cols[k] for k in ("grid_u", "grid_v", "grid_col")}}


def one_patch(a: argparse.Namespace, name: str, paths: list[Path]) -> tuple[dict[str, Any], dict[str, Any]]:
    item1, item2, fields, angles, fit, fit_wo, fit1, fit2 = paths
    root = fields / a.surf / "box"
    edges = a.out / "edges" / name
    edges.mkdir(parents=True, exist_ok=True)
    DM.context(item1, item2, fields, a.surf, a.noise, edges, CANDS[0])
    W = DM._W
    tm = json.loads((fields / a.surf / "measures" / "measures.json").read_text())["Boxes"]["box"]["Candidates"]
    rec: dict[str, Any] = {"Columns": len(W["vertex"]), "Fields": {}, "Starts": {}, "Fits": {},
                           "Patch": json.loads((item1 / "box" / "run.json").read_text())["Counts"],
                           "Angles": json.loads((angles / "angles.json").read_text())}
    F: dict[str, RD.Field] = {}
    dep: dict[str, Any] = {}
    for c in CANDS:
        r_, F[c] = DM.field_record(root / c, edges, W["ctx"], W["sigma"], W["A"], W["b"], W["groups"], W["vgroups"])
        dep[c] = depths(root / c, edges / f"{c}.npz")
        e, b = dep[c]["edge"], dep[c]["band"]
        ok = np.isfinite(e) & np.isfinite(b)
        r_["DepthBelowSurface"] = dict(Edge=RD.pq(e, (5, 25, 50, 75, 95)), Band=RD.pq(b, (5, 25, 50, 75, 95)),
                                       Rho=float(stats.spearmanr(e[ok], b[ok])[0]), n=int(ok.sum()))
        r_["Convergence"] = convergence(F[c])
        r_["Item3"] = {k: tm[c][k] for k in ("EVDepthToEdge", "DarkestBand", "Guards", "GradNorm_p5_p50_p95",
                                             "NonMonotoneToWM", "NonMonotoneFullPath", "CoordinateSpreads", "Starts",
                                             "ColumnsWithWMEvent", "ContrastEdge", "FlatMapDistortion")}
        rec["Fields"][c] = r_
    for lab, x, y in PAIRS:
        gx, gy = W["ctx"].grad(F[x].tau), W["ctx"].grad(F[y].tau)
        with np.errstate(invalid="ignore", divide="ignore"):
            cos = (gx * gy).sum(1) / np.linalg.norm(gx, axis=1) / np.linalg.norm(gy, axis=1)
        s: dict[str, Any] = {"angle": RD.pq(np.degrees(np.arccos(np.clip(cos, -1, 1))), (50, 90))}
        for uq in RD.US:
            s[f"u{uq:g}"] = RD.pq(np.linalg.norm(F[x].at(uq) - F[y].at(uq), axis=1), (50, 90))
        s["edge"] = RD.pq(np.linalg.norm(F[x].at(F[x].edge) - F[y].at(F[y].edge), axis=1), (50, 90))
        rec["Starts"][lab] = s
    for lab, p in (("D3-D0", fit), ("D3-wO", fit_wo), ("D3-D0, echo 1", fit1), ("D3-D0, echo 2", fit2)):
        rj = json.loads((p / "run.json").read_text())
        rec["Fits"][lab] = dict(Settings=rj["Settings"], Seconds=rj["Seconds"], PeakMemoryGB=rj["PeakMemoryGB"],
                                **{k: rj["Counts"][k] for k in ("FitInfo", "Reversals", "Shifts", "ShiftShareAtBound", "R")})
    rec["NoiseFloor"], r, tau = noise_floor(fit, fit1, fit2)
    return rec, dict(r=r, tau=tau, depths=dep)


def noise_figure(name: str, m: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = m["depths"]["D0"]
    gc = g["grid_col"]
    ext = (g["grid_u"][0], g["grid_u"][-1], g["grid_v"][0], g["grid_v"][-1])
    r = m["r"]
    cols = (("both echoes", r["both"]), ("echo 1 alone", r["echo1"]), ("echo 2 alone", r["echo2"]),
            ("echo 1 − echo 2", r["echo1"] - r["echo2"]))
    fig, ax = plt.subplots(len(MAP_LEVELS), 4, figsize=(17, 12), constrained_layout=True)
    for i, lv in enumerate(MAP_LEVELS):
        j = int(np.argmin(np.abs(m["tau"] - lv)))
        for q, (lab, x) in zip(ax[i], cols, strict=True):
            h = q.imshow(np.where(gc >= 0, x[np.maximum(gc, 0), j], np.nan).T, origin="lower", extent=ext, vmin=-0.4,
                         vmax=0.4, cmap="RdBu_r")
            q.set_title(f"{lab}, λ = {lv:g}", fontsize=10)
    fig.colorbar(h, ax=ax, label="r = u − λ (mm of D0's depth)", shrink=0.6)
    fig.suptitle(f"{name}: D3's correction from D0, by the echoes the fit uses (range ± 0.4 in every map)", fontsize=12)
    fig.savefig(path, dpi=70)
    plt.close(fig)


def depth_figure(M: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show = [(c, k) for c in ("D0", "D3-D0-e0.2-w2") for k in ("edge", "band")]
    lim = {k: np.nanpercentile(np.concatenate([m["depths"][c][k] for m in M.values() for c, q in show if q == k]), [1, 99])
           for k in ("edge", "band")}
    fig, ax = plt.subplots(len(M), 4, figsize=(18, 4.6 * len(M)), constrained_layout=True, squeeze=False)
    for row, (name, m) in zip(ax, M.items(), strict=True):
        for q, (c, k) in zip(row, show, strict=True):
            g = m["depths"][c]
            gc = g["grid_col"]
            h = q.imshow(np.where(gc >= 0, g[k][np.maximum(gc, 0)], np.nan).T, origin="lower", vmin=lim[k][0], vmax=lim[k][1],
                         extent=(g["grid_u"][0], g["grid_u"][-1], g["grid_v"][0], g["grid_v"][-1]), cmap="viridis")
            q.set_title(f"{name}: {'contrast edge' if k == 'edge' else 'dark band'}, {c}", fontsize=10)
            q.set_xlabel("u (mm)")
            q.set_ylabel("v (mm)")
            fig.colorbar(h, ax=q, label="mm below the surface", fraction=0.046)
    fig.suptitle("depth below the surface S2c along the column (mm of path); one range for the edge, one for the band; "
                 "white: not found", fontsize=11)
    fig.savefig(path, dpi=75)
    plt.close(fig)


def fmt(x: Any, n: int = 3) -> str:
    if x is None:
        return "–"
    if isinstance(x, (list, tuple)):
        return " / ".join(fmt(v, n) for v in x)
    return str(x) if isinstance(x, int) else f"{x:.{n}f}"


def tables(R: dict[str, Any]) -> str:
    names = list(R)
    L: list[str] = []

    def table(title: str, head: list[str], rows: list[tuple[str, Any]], keys: tuple[str, ...] | list[str]) -> None:
        """rows: (label, fn(patch record, key) -> str); one column per key and patch."""
        L.extend([f"### {title}", "", "| " + " | ".join([head[0], *(f"{h}, {n}" for h in head[1:] for n in names)]) + " |",
                  "|" + "---|" * (1 + len(keys) * len(names))])
        L.extend("| " + " | ".join([lab, *(fn(R[n], k) for k in keys for n in names)]) + " |" for lab, fn in rows)
        L.append("")

    def ev(p: Any, c: str, k: str, q: str = "EV") -> str:
        return fmt(p["Fields"][c]["Item3"]["EVDepthToEdge"][k][q])

    def grp(p: Any, c: str) -> Any:
        return p["Fields"][c]["Groups"]["all"]

    first = p0 = R[names[0]]["Fields"]["D0"]["Item3"]["EVDepthToEdge"]
    raw = next(k for k in first if k.startswith("raw") and k.endswith("3"))
    raw1 = raw[:-1] + "1"
    del p0
    short = ["D0", "D2a-wO", "D3-D0", "D3-wO"]
    table("The four fields, each on its own columns", ["measure", *short], [
        ("echo 3 EV, raw, to the edge + 0.5", lambda p, c: ev(p, c, raw)),
        ("the same, pooled over the samples", lambda p, c: ev(p, c, raw, "EVp")),
        ("echo 1 EV, raw, to the edge + 0.5", lambda p, c: ev(p, c, raw1)),
        ("echo 3 EV, trend removed, to the edge + 0.5", lambda p, c: ev(p, c, "dt_echo3")),
        ("the same, pooled over the samples", lambda p, c: ev(p, c, "dt_echo3", "EVp")),
        ("SD of the coordinate at the edge", lambda p, c: fmt(grp(p, c)["Spread"]["EdgeSD"])),
        ("SD of the coordinate at the band", lambda p, c: fmt(grp(p, c)["Spread"]["BandSD"])),
        ("band / thickness (label), IQR", lambda p, c: fmt(p["Fields"][c]["Item3"]["DarkestBand"].get("IQR"))),
        ("band against edge, slope", lambda p, c: fmt(grp(p, c)["Spread"].get("Slope"), 2)),
        ("band against edge, ρ", lambda p, c: fmt(grp(p, c)["Spread"].get("Rho"), 2)),
        ("∇τ to n̂, median (cortex mask, c ≥ 0.7), °", lambda p, c: fmt(p["Fields"][c]["Item3"]["Guards"]["AngleToN"]["Median"], 1)),
        ("∇τ to n̂, p90, °", lambda p, c: fmt(p["Fields"][c]["Item3"]["Guards"]["AngleToN"]["P90"], 1)),
        ("|∇τ| p5 / p50 / p95", lambda p, c: fmt(p["Fields"][c]["Item3"]["GradNorm_p5_p50_p95"], 2)),
        ("folds, voxels", lambda p, c: str(p["Fields"][c]["Item3"]["Guards"]["FoldVoxels"])),
        ("patch voxels with a gradient", lambda p, c: str(p["Fields"][c]["Item3"]["Guards"]["PatchVoxelsWithGradient"])),
        ("columns not monotone to the WM label", lambda p, c: str(p["Fields"][c]["Item3"]["NonMonotoneToWM"]["n"])),
        ("columns not monotone, whole path", lambda p, c: str(p["Fields"][c]["Item3"]["NonMonotoneFullPath"]["n"])),
        ("columns with a WM entry", lambda p, c: str(p["Fields"][c]["Item3"]["ColumnsWithWMEvent"])),
        ("columns with an edge", lambda p, c: str(p["Fields"][c]["ColumnsWithEdge"])),
        ("columns", lambda p, c: str(p["Columns"])),
    ], CANDS)
    bands = [f"{lo:g}-{hi:g}" for lo, hi in BANDS] + ["all"]
    table("Echo 3 EV (raw) by band of the field's own coordinate", ["band", *short],
          [(b, lambda p, c, b=b: fmt(grp(p, c)["EV3"][b])) for b in bands], CANDS)
    table("The two starts (median / p90)", ["D0's side against D2a-wO's side", *(x[0] for x in PAIRS)],
          [(lab, lambda p, c, k=k: fmt(p["Starts"][c][k], 1 if k == "angle" else 2))
           for lab, k in (("angle between the gradients, °", "angle"), ("columns' distance at u = 1, mm", "u1"),
                          ("at u = 2", "u2"), ("at u = 3", "u3"), ("at the edge", "edge"))], [x[0] for x in PAIRS])

    def an(p: Any, c: str) -> Any:
        return p["Angles"]["Fields"][c]

    rows = [(f"arrival at the edge, {g}", lambda p, c, g=g: fmt(an(p, c)["Arrival1mm"][g], 1)) for g in DM.GROUPS]
    rows += [("the plane's normal, 1.0 against 0.5 mm, p50 / p90", lambda p, c: fmt(an(p, c)["NormalVsNormal_p50_p90"]["all"], 1))]
    rows += [("edge points' RMS distance from the plane, mm", lambda p, c: fmt(an(p, c)["PlaneRMSmm"]["all"], 2)),
             ("that over their extent in the plane's shorter axis", lambda p, c: fmt(an(p, c)["PlaneRMSOverExtent"]["all"], 2))]
    rows += [(f"column to n̂, u {b}", lambda p, c, b=b: fmt(an(p, c)["ToNByBand"][b]["all"], 1))
             for b in R[names[0]]["Angles"]["Fields"]["D0"]["ToNByBand"]]
    table("The direction of the columns (degrees, p5 / p50 / p95 unless said)", ["angle", *short], rows, CANDS)
    table("Convergence of the columns: a disc triangle's area at u over its area at the surface", ["", *short],
          [(f"u = {uq:g}: {lab}", lambda p, c, k=f"u{uq:g}", q=q: fmt(p["Fields"][c]["Convergence"][k][q], 2))
           for uq in RD.US for lab, q in (("median", "Median"), ("share below 0.1", "ShareBelowTenth"))], CANDS)
    nf = [k for k in R[names[0]]["NoiseFloor"] if k != "MaxAbsLevelMean"]
    qs = ("SD_both", "SD_echo1", "SD_echo2", "SD_diff", "SD_diff_over_sqrt2", "r_1_2", "Repeats", "r_1_both", "r_2_both")
    table("The noise floor of D3's correction r from D0, by level", ["levels", "SD r both", "SD r echo 1", "SD r echo 2",
          "SD (r1 − r2)", "that / √2", "corr r1, r2", "repeats", "corr r1, both", "corr r2, both"],
          [(b, lambda p, q, b=b: fmt(p["NoiseFloor"][b][q], 3 if q.startswith("SD") else 2)) for b in nf], qs)
    table("Depth below the surface, mm of path (p5 / p25 / p50 / p75 / p95)", ["", *short], [
        ("contrast edge", lambda p, c: fmt(p["Fields"][c]["DepthBelowSurface"]["Edge"], 2)),
        ("dark band", lambda p, c: fmt(p["Fields"][c]["DepthBelowSurface"]["Band"], 2)),
        ("ρ of the two over the columns", lambda p, c: fmt(p["Fields"][c]["DepthBelowSurface"]["Rho"], 2))], CANDS)
    fits = list(R[names[0]]["Fits"])
    table("The fits", ["", *fits], [
        ("columns with a reversal", lambda p, c: str(p["Fits"][c]["Reversals"]["ColumnsWithReversal"])),
        ("CG converged in every outer iteration", lambda p, c: "yes" if all(q["cg_flag"] == 0 for q in p["Fits"][c]["FitInfo"]) else "NO"),
        ("shifts at the ± 0.3 bound", lambda p, c: fmt(p["Fits"][c]["ShiftShareAtBound"], 4)),
        ("SD of r, all levels", lambda p, c: fmt(p["Fits"][c]["R"].get("SD"))),
        ("seconds", lambda p, c: fmt(p["Fits"][c]["Seconds"], 0)),
        ("peak memory, GB", lambda p, c: fmt(p["Fits"][c]["PeakMemoryGB"], 1))], fits)
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("surf")
    ap.add_argument("noise", type=Path)
    ap.add_argument("--patch", nargs=9, action="append", required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    R: dict[str, Any] = {}
    M: dict[str, Any] = {}
    for name, *paths in a.patch:
        R[name], M[name] = one_patch(a, name, [Path(p) for p in paths])
        noise_figure(name, M[name], a.out / f"noise-{name}.png")
        print(name, "done", flush=True)
    depth_figure(M, a.out / "depth-maps.png")
    (a.out / "compare.json").write_text(json.dumps(R, indent=1, default=float))
    (a.out / "tables.md").write_text(tables(R))


if __name__ == "__main__":
    main()
