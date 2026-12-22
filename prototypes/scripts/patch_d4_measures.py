"""Work item 5 of docs/plans/patch-outside-in.md, D4: the solve's own tables
and figures (the settling list, per iteration).

    patch_d4_measures.py ITEM1 ITEM2 ITEM5 SURF_NAME NOISE_JSON OUT_DIR
        --ref NAME [--ref NAME ...] --run NAME [--run NAME ...]
        [--d3 NAME] [--maps RUN:K[,K...][+RUN:K...]] [--workers 8]

ITEM5/SURF_NAME/box/<cand>/ holds each field as a τ candidate of item 3
(tau.nii.gz, columns/columns.npz by patch_columns.py with its default
rules); ITEM5/box/orient.npz as item 3's. --ref: fields that are not D4's
(D0 first: it defines the groups). --run NAME: a patch_d4.py run
(<NAME>/run.json, <NAME>-it<k>/). --d3: D3's one pass (for the maps).

Per field (references and every iteration that has columns):
- guards, by patch_d3_write2.field_stats (item 3's stencil and ĝ_D0 at the
  patch voxels): |∇τ| p5 / p50 / p95 and the fold voxels (∇τ · ĝ_D0 < 0);
- the columns that are not monotone (to the WM event; the full path);
- the contrast edge per column (patch_tau_measures.contrast_edge), written
  to OUT_DIR/edges/<cand>.npz with item 3's keys (never into the field's own
  directory: a reference may be a link to another item's);
- explained variance of raw echo 3 and echo 1 on the field's own columns,
  patch_tau_measures.explained on bins of 0.08 of the coordinate, the
  samples up to the column's coordinate at the contrast edge + 0.5 mm of
  path (item 3's "extended range"): over all levels, and within each band
  of the coordinate (patch_d3_diag.BANDS; the bins of that band only);
- the SD of the coordinate at the contrast edge and at the dark band
  (patch_d3_rounds.Field: patch_tau_measures.darkest_band, fraction × the
  depth at the WM event), the band's coordinate over the edge's (its SD:
  the band as a share of the thickness), the band against the edge (slope,
  Spearman ρ).
Each for the groups "all", "sulcus" (the tenth of the disc's columns at the
bottom of the sulcus, the rule of patch_d3_rounds.py, from the first --ref)
and "rest"; the voxel guards by the group of the nearest disc vertex.

Also the median coordinate at the WM entry and at the contrast edge (the
scale's drift). The shifts are in units of τ, so between fields of different
scale their rms is compared after division by the field's median |∇τ| at the
patch voxels.

Per iteration, from the run's record: the levels' mean of τ − τ_start, |δ| p50 / p95 by band, the weighted
rms of the shifts before it, the CG count and relative residual.

The direction's checks, by patch_d3_rounds.py's definitions (that script
needs two rounds per start, so they are computed here): the arrival angle at
the contrast edge (the column's tangent against the normal of the plane
fitted to the edge points within 1.0 mm of the column's own edge point in 3D,
at least 5; the rounds rule, columns within 0.5 mm on the flat map, fails
where columns converge and is kept in the JSON as ArrivalAngleFlat), and the spreading (each disc triangle's area at u = 1, 2, 3 over
its area at the surface: Spearman ρ with s·H, medians by decile of s·H).

Written to OUT_DIR: d4_measures.json, d4_measures.md, d4-curves.png (the
per-iteration numbers of every run), d4-maps-<RUN>.png (τ − τ_ref0 on the
flat grid of the first reference's columns-end4.4-u0 at u = 1.2, 2.0, 2.8
for --maps' iterations, beside --d3's; trilinear at the columns' samples).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from scipy import stats
from scipy.spatial import cKDTree

import patch_d3_lib as DL
import patch_d3_rounds as RD
import patch_tau_lib as TL
import patch_tau_measures as TM
from patch_d3_diag import BANDS
from patch_d3_write2 import field_stats

MAP_DEPTHS = (1.2, 2.0, 2.8)
MAP_RANGE = 0.4
GROUPS = ("all", "sulcus", "rest")


def sulcus_columns(ctx: Any, s: Any, f0: RD.Field) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
    """patch_d3_rounds.py's "sulcus" group on f0's columns."""
    vert = f0.vertex
    N = len(vert)
    nrm = np.asarray(s.normals, np.float64)
    V = s.V_mm
    d1 = f0.at(np.full(N, 1.0)) - f0.p[:, 0]
    sgn = -1.0 if np.nanmedian((d1 * nrm[vert]).sum(1)) > 0 else 1.0
    nout = nrm * sgn
    nb = cKDTree(V).query_ball_point(V[vert], 1.0)
    conc = np.array([np.mean(((V[j] - V[v]) * nout[v]).sum(1)) for v, j in zip(vert, nb, strict=True)])
    H = ctx.H[vert]
    rho, _ = stats.spearmanr(H, conc)
    sH = np.sign(rho) * H
    sul: np.ndarray = sH >= np.percentile(sH, 90)
    return sul, dict(Columns=int(sul.sum()), SignOfH=float(np.sign(rho)), RhoHConcavity=round(float(rho), 4)), sH


ARRIVAL_MM = 1.0


def direction_checks(f: RD.Field, tri: np.ndarray, sH: np.ndarray, groups: dict[str, np.ndarray]) -> dict[str, Any]:
    N = len(f.vertex)
    uv = np.asarray(f.z["uv"], np.float64)
    E, T = f.at(f.edge), f.tangent(f.edge)
    okE, okT = np.isfinite(E).all(1), np.isfinite(T).all(1)
    fin = np.flatnonzero(okE)
    nb3: list[Any] = [np.zeros(0, np.int64)] * N
    for c, js in zip(fin, cKDTree(E[fin]).query_ball_point(E[fin], ARRIVAL_MM), strict=True):
        nb3[c] = fin[js]

    def arrival(nb: Any) -> np.ndarray:
        arr = np.full(N, np.nan)
        for c in np.flatnonzero(okT & okE):
            j = np.asarray(nb[c])
            j = j[okE[j]]
            if len(j) < 5:
                continue
            P = E[j] - E[j].mean(0)
            nvec = np.linalg.eigh(P.T @ P)[1][:, 0]
            arr[c] = np.degrees(np.arccos(min(1.0, abs(float(T[c] @ nvec)))))
        return arr

    arr, flat = arrival(nb3), arrival(cKDTree(uv).query_ball_point(uv, 0.5))

    def area(P: np.ndarray) -> np.ndarray:
        out: np.ndarray = 0.5 * np.linalg.norm(np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]]), axis=1)
        return out

    a0, sHt = area(f.p[:, 0]), sH[tri].mean(1)
    dec = np.digitize(sHt, np.percentile(sHt, np.arange(10, 100, 10)))
    spread: dict[str, Any] = {}
    for uq in RD.US:
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = area(f.at(np.full(N, uq))) / a0
        ok = np.isfinite(ratio) & (a0 > 0)
        med = [round(float(np.median(ratio[ok & (dec == i)])), 4) if (ok & (dec == i)).any() else None for i in range(10)]
        spread[f"u{uq:g}"] = dict(Triangles=int(ok.sum()), MedianByDecileOfSH=med,
                                  SpearmanRhoWithSH=round(float(stats.spearmanr(sHt[ok], ratio[ok])[0]), 4))
    return dict(ArrivalAngle=RD.by_group(lambda m: RD.pq(arr[m], (50, 90)), groups),
                ArrivalAngleFlat=RD.by_group(lambda m: RD.pq(flat[m], (50, 90)), groups), Spreading=spread)


def ev_bands(z: dict[str, np.ndarray], lim: np.ndarray, echo: int, m: np.ndarray) -> dict[str, Any]:
    """EV of a raw echo to the limit: all levels, and by band."""
    d = np.asarray(z["u_coord"], np.float64)
    bins = np.floor(d / TM.EV_DEPTH_BIN + 1e-9).astype(int)
    nb = int(bins.max()) + 1
    x = np.where((d[None, :] <= lim[:, None]) & m[:, None], np.asarray(z["unfold"], np.float64)[..., echo], np.nan)
    B = np.broadcast_to(bins[None, :], x.shape)
    out: dict[str, Any] = {"all": TM.explained(x.ravel(), B.ravel(), nb)[0]}
    for lo, hi in BANDS:
        j = (d >= lo) & (d < hi)
        out[f"{lo:g}-{hi:g}"] = TM.explained(x[:, j].ravel(), (B[:, j] - bins[j].min()).ravel(),
                                             int(bins[j].max() - bins[j].min()) + 1)[0]
    return out


def field_record(d: Path, edges: Path, ctx: Any, sigma: np.ndarray, A: np.ndarray, b: np.ndarray, groups: dict[str, np.ndarray] | None,
                 vgroups: dict[str, np.ndarray] | None) -> tuple[dict[str, Any], RD.Field]:
    z = dict(np.load(d / "columns" / "columns.npz"))
    _, arrays = TM.contrast_edge(z, sigma)
    edges.mkdir(parents=True, exist_ok=True)
    np.savez(edges / f"{d.name}.npz", **arrays)
    f = RD.Field(d, edges / f"{d.name}.npz", A, b)
    N = len(f.vertex)
    gr = groups or {"all": np.ones(N, bool)}
    g = ctx.grad(f.tau)
    gok = np.all(np.isfinite(g), 1)
    gn = np.linalg.norm(g, axis=1)
    both = gok & np.all(np.isfinite(ctx.g), 1)
    fold = np.zeros(len(g), bool)
    fold[both] = (g[both] * ctx.g[both]).sum(1) < 0
    vg = vgroups or {"all": np.ones(len(g), bool)}
    rec: dict[str, Any] = dict(Guards=field_stats(f.tau, ctx), ColumnsWithEdge=int(np.isfinite(f.edge).sum()), Groups={})
    lim = np.asarray(arrays["limit_depth"], np.float64)
    mono = np.asarray(z["monotone"], bool)
    monof = np.asarray(z["monotone_full_path"], bool)
    for name, m in gr.items():
        sp_ = RD.spread_rec(f.edge, f.band, m)
        with np.errstate(invalid="ignore", divide="ignore"):
            share = (f.band / f.edge)[m]
        sp_["BandShareSD"] = round(float(np.nanstd(share)), 4)
        vm = vg[name]
        rec["Groups"][name] = dict(
            MedianAtWMEntry=round(float(np.nanmedian(np.asarray(z["depth_wm"], np.float64)[m])), 4),
            MedianAtEdge=round(float(np.nanmedian(f.edge[m])), 4),
            Columns=int(m.sum()), Spread=sp_, EV3=ev_bands(z, lim, 2, m), EV1=ev_bands(z, lim, 0, m),
            NonMonotoneToWM=int((~mono & m).sum()), NonMonotoneFullPath=int((~monof & m).sum()),
            FoldVoxels=int((fold & vm).sum()), PatchVoxels=int(vm.sum()),
            GradNorm_p5_p50_p95=RD.pq(gn[vm & gok], (5, 50, 95)))
    return rec, f


_W: dict[str, Any] = {}


def context(item1: Path, item2: Path, item5: Path, surf_name: str, noise: Path, edges: Path, ref0: str) -> None:
    """What every field needs, once per process (_W)."""
    from baillarger.orient_noise import read_noise

    root = item5 / surf_name / "box"
    sigma = np.asarray(read_noise(noise).sigma, np.float64)
    ctx = TM.BoxCtx("box", item1, item2, item5, surf_name)
    A, b = ctx.surf.to_mm_A, ctx.surf.to_mm_b
    s = TM.SL.read_surface(item2 / "box" / surf_name, ctx.box)
    z = dict(np.load(root / ref0 / "columns" / "columns.npz"))
    tmp = edges / f".{ref0}-{os.getpid()}.npz"
    np.savez(tmp, **TM.contrast_edge(z, sigma)[1])
    f0 = RD.Field(root / ref0, tmp, A, b)
    tmp.unlink()
    sul, sinfo, sH = sulcus_columns(ctx, s, f0)
    N = len(f0.vertex)
    _, near = cKDTree(s.V_mm[f0.vertex]).query(ctx.pijk.astype(np.float64) @ A.T + b)
    na = np.zeros(0, np.int64) if ctx.ang is None else cKDTree(s.V_mm[f0.vertex]).query(
        ctx.ang["ijk"].astype(np.float64) @ A.T + b)[1]
    col_of = -np.ones(len(s.V_mm), np.int64)
    col_of[f0.vertex] = np.arange(N)
    tri = col_of[s.F]
    _W.update(ctx=ctx, sigma=sigma, A=A, b=b, edges=edges, vertex=f0.vertex, sinfo=sinfo, sH=sH,
              agroups={"all": np.ones(len(na), bool), "sulcus": sul[na], "rest": ~sul[na]},
              tri=tri[(tri >= 0).all(1)], groups={"all": np.ones(N, bool), "sulcus": sul, "rest": ~sul},
              vgroups={"all": np.ones(len(near), bool), "sulcus": sul[near], "rest": ~sul[near]})


def angle_rec(tau: np.ndarray) -> dict[str, Any] | None:
    """Median angle of ∇τ to n̂ (degrees), item 3's measure
    (BoxCtx.angle_by_wm_face), by group: over all its voxels, and by the
    distance to the WM face."""
    ctx = _W["ctx"]
    if ctx.ang is None:
        return None
    out: dict[str, Any] = {}
    for name, m in _W["agroups"].items():
        c = copy.copy(ctx)
        c.ang = dict(ctx.ang, ijk=ctx.ang["ijk"][m], n=ctx.ang["n"][m], bin=ctx.ang["bin"][m])
        by = c.angle_by_wm_face(tau)
        c.ang = dict(c.ang, bin=np.zeros(int(m.sum()), np.int64))
        one = c.angle_by_wm_face(tau)["Bins"][0]
        out[name] = dict(Median=one["Median"], n=one["n"], Bins=by["Bins"])
    return out


def record_key(d: Path, inputs: list[Path]) -> str:
    """A field's record is reused only for the same field, columns, inputs and
    code: contents of the prototype scripts, path, size and mtime of the rest."""
    h = hashlib.sha256()
    for q in sorted(Path(__file__).resolve().parent.glob("*.py")):
        # of this file, only what computes a record: not main's tables and figures
        h.update(q.read_bytes().split(b"\ndef main(")[0] if q.name == Path(__file__).name else q.read_bytes())
    for q in [d / "tau.nii.gz", d / "columns" / "columns.npz", *inputs]:
        st = q.resolve().stat()
        h.update(f"{q.resolve()} {st.st_size} {st.st_mtime_ns}".encode())
    return h.hexdigest()


def one_field(d: Path) -> dict[str, Any]:
    rec, f = field_record(d, _W["edges"], _W["ctx"], _W["sigma"], _W["A"], _W["b"], _W["groups"], _W["vgroups"])
    if not np.array_equal(f.vertex, _W["vertex"]):
        raise SystemExit(f"{d}: columns differ in their vertices")
    rec["AngleToN"] = angle_rec(f.tau)
    rec["Direction"] = direction_checks(f, _W["tri"], _W["sH"], _W["groups"])
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("item1", "item2", "item5"):
        ap.add_argument(x, type=Path)
    ap.add_argument("surf_name")
    ap.add_argument("noise", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--ref", action="append", required=True)
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--d3", default=None)
    ap.add_argument("--maps", action="append", default=[], help="RUN:K[,K...][+RUN:K...], one figure each; repeatable")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    root = a.item5 / a.surf_name / "box"
    a.out_dir.mkdir(parents=True, exist_ok=True)
    edges = a.out_dir / "edges"
    edges.mkdir(parents=True, exist_ok=True)
    cargs = (a.item1, a.item2, a.item5, a.surf_name, a.noise, edges, a.ref[0])
    context(*cargs)
    sinfo, N = _W["sinfo"], len(_W["vertex"])
    runs = {name: json.loads((root / name / "run.json").read_text()) for name in a.run}
    names = [*a.ref, *(f"{n}-it{it['Iteration']}" for n, rj in runs.items() for it in rj["Counts"]["Iterations"])]
    have = [n for n in names if (root / n / "columns" / "columns.npz").exists()]
    recdir = a.out_dir / "records"
    recdir.mkdir(parents=True, exist_ok=True)
    inputs = [a.noise, root / "orient-wO.npz", root / a.ref[0] / "tau.nii.gz", root / a.ref[0] / "columns" / "columns.npz"]
    key = {n: record_key(root / n, [q for q in inputs if q.exists()]) for n in have}
    recs: dict[str, Any] = {}
    for n in have:
        q = recdir / f"{n}.json"
        if q.exists() and (edges / f"{n}.npz").exists():
            old = json.loads(q.read_text())
            if old["Key"] == key[n]:
                recs[n] = old["Record"]
    todo = [n for n in have if n not in recs]
    if todo:
        with ProcessPoolExecutor(min(a.workers, len(todo)), mp_context=get_context("spawn"), initializer=context,
                                 initargs=cargs) as ex:
            for n, rec_ in zip(todo, ex.map(one_field, [root / n for n in todo]), strict=True):
                recs[n] = json.loads(json.dumps(rec_, default=float))
                (recdir / f"{n}.json").write_text(json.dumps(dict(Key=key[n], Record=recs[n])))
    recs = {n: recs[n] for n in have}
    res: dict[str, Any] = dict(Refs={n: recs[n] for n in a.ref if n in recs}, Runs={}, Sulcus=sinfo,
                               Missing=[n for n in names if n not in recs],
                               Direction={n: r_["Direction"] for n, r_ in recs.items()},
                               AngleToN={n: r_["AngleToN"] for n, r_ in recs.items()})
    for name in a.run:
        rj = runs[name]
        its = []
        for it in rj["Counts"]["Iterations"]:
            k = it["Iteration"]
            rec: dict[str, Any] = dict(
                Iteration=k, RmsBefore=it["ShiftsBefore"]["WeightedRms"],
                RmsBeforeByDirection=it["ShiftsBefore"]["WeightedRmsByDirection"],
                RmsBeforeByBand=it["ShiftsBefore"].get("WeightedRmsByBand"),
                WeightMedianByBand=it["ShiftsBefore"].get("WeightMedianByBand"),
                LevelNodes=it["Solve"].get("LevelNodes"), LevelMeanDelta=it["Solve"].get("LevelMeanDelta"),
                LevelSupport=it["Solve"].get("LevelSupport"),
                ShareAtBound=it["ShiftsBefore"]["ShareAtBound"], PairsWithWeight=it["ShiftsBefore"]["PairsWithWeight"],
                CG=it["Solve"]["CGIterations"], CGRel=it["Solve"]["CGRelResidual"], Converged=it["Solve"]["Converged"],
                Step_p50_p95=it.get("Step_p50_p95"), Total_p50_p95=it.get("Total_p50_p95"))
            rec.update(recs.get(f"{name}-it{k}", {}))
            its.append(rec)
        # the shifts on each iteration's own field: the next iteration's "before", or the final measurement
        after = [r_["RmsBefore"] for r_ in its[1:]] + [(rj["Counts"].get("Final") or {}).get("WeightedRms")]
        for r_, v in zip(its, after, strict=True):
            r_["RmsOnField"] = v
            gm = r_["Groups"]["all"]["GradNorm_p5_p50_p95"][1] if r_.get("Groups") else None
            r_["RmsOverMedianGrad"] = round(v / gm, 5) if v is not None and gm else None
        res["Runs"][name] = dict(Settings={k: rj["Settings"].get(k) for k in ("MuT", "MuN", "Nu", "Iterations", "Start", "Gauge", "DataRowsIn",
                                                                              "DataPairs", "RegularityOn")},
                                 Ended=rj["Counts"].get("Ended"), Final=rj["Counts"].get("Final"), Iterations=its)
    (a.out_dir / "d4_measures.json").write_text(json.dumps(res, indent=1, default=str))

    # ---- markdown
    bn = [f"{lo:g}-{hi:g}" for lo, hi in BANDS]

    def fv(x: Any) -> str:
        if x is None:
            return "–"
        if isinstance(x, list | tuple):
            return "/".join(fv(v) for v in x)
        return f"{x:.4g}" if isinstance(x, float) else str(x)

    L = ["# D4: the solve's tables", "",
         f"Sulcus group: {sinfo['Columns']} of {N} columns. EV = explained variance of the raw echo on the field's own "
         "columns, to the contrast edge + 0.5 mm.", ""]
    for name, run in res["Runs"].items():
        st = run["Settings"]
        L += [f"## {name} (μ_t {st['MuT']:g}, μ_n {st['MuN']:g}, ν {st['Nu']:g}; gauge: {st.get('Gauge')}; data rows in {st.get('DataRowsIn') or 'tau'}: {st.get('DataPairs')}; "
              f"{run['Ended']})", "",
              "| it | rms of shifts before | rms level/between/normal | CG | rel. residual | ǀδǀ p50/p95 all | "
              + " | ".join(f"ǀδǀ {x}" for x in bn) + " | folds all/sulcus | ǀ∇τǀ p5/p50/p95 | not monotone to WM/full | "
              "EV3 all | EV3 sulcus | EV1 all |", "|" + "---|" * (12 + len(bn))]
        for it in run["Iterations"]:
            g = it.get("Groups")
            sp_ = it.get("Step_p50_p95") or {}
            rbd = it["RmsBeforeByDirection"]
            L.append(f"| {it['Iteration']} | {fv(it['RmsBefore'])} | {fv([rbd['level'], rbd['between'], rbd['normal']])} | "
                     f"{it['CG']}{'' if it['Converged'] else ' (not converged)'} | {it['CGRel']:.1e} | {fv(sp_.get('all'))} | "
                     + " | ".join(fv(sp_.get(x)) for x in bn) + " | "
                     + (f"{g['all']['FoldVoxels']}/{g['sulcus']['FoldVoxels']} | {fv(g['all']['GradNorm_p5_p50_p95'])} | "
                        f"{g['all']['NonMonotoneToWM']}/{g['all']['NonMonotoneFullPath']} | {fv(g['all']['EV3']['all'])} | "
                        f"{fv(g['sulcus']['EV3']['all'])} | {fv(g['all']['EV1']['all'])} |" if g else "– | – | – | – | – | – |"))
        if run["Final"]:
            L += ["", f"Shifts on the final field: weighted rms {fv(run['Final']['WeightedRms'])}, by direction "
                  f"{fv(list(run['Final']['WeightedRmsByDirection'].values()))}, share at the bound "
                  f"{fv(run['Final']['ShareAtBound'])}."]
        fin = run["Final"] or {}
        if any(it.get("RmsBeforeByBand") for it in run["Iterations"]):
            L += ["", "Weighted rms of the shifts before the iteration, by band of the first voxel's coordinate; then the "
                  "median weight by band:", "",
                  "| it | " + " | ".join(f"rms {x}" for x in bn) + " | " + " | ".join(f"weight {x}" for x in bn) + " |",
                  "|" + "---|" * (1 + 2 * len(bn))]
            for it in [*run["Iterations"], dict(Iteration="final", RmsBeforeByBand=fin.get("WeightedRmsByBand"),
                                                WeightMedianByBand=fin.get("WeightMedianByBand"))]:
                if it.get("RmsBeforeByBand"):
                    L.append(f"| {it['Iteration']} | " + " | ".join(fv(it["RmsBeforeByBand"][x]) for x in bn) + " | "
                             + " | ".join(fv(it["WeightMedianByBand"][x]) for x in bn) + " |")
        L += ["", "Scale: the median coordinate at the WM entry and at the contrast edge (all / sulcus); the shifts' "
              "weighted rms on this field, and divided by the field's median ǀ∇τǀ; the levels' mean of τ − τ_start after "
              "the solve (largest ǀmeanǀ over the levels, and the means at u = 1.2, 2, 2.8, 3.6):", "",
              "| it | WM entry | contrast edge | rms on this field | rms / median ǀ∇τǀ | max ǀlevel meanǀ | "
              "level means |", "|" + "---|" * 7]
        for it in run["Iterations"]:
            g = it.get("Groups")
            if not g:
                continue
            ln_, lm = it.get("LevelNodes"), it.get("LevelMeanDelta")
            at = [lm[int(np.argmin(np.abs(np.asarray(ln_) - x)))] for x in (1.2, 2.0, 2.8, 3.6)] if lm else None
            L.append(f"| {it['Iteration']} | {fv([g[q]['MedianAtWMEntry'] for q in ('all', 'sulcus')])} | "
                     f"{fv([g[q]['MedianAtEdge'] for q in ('all', 'sulcus')])} | {fv(it['RmsOnField'])} | "
                     f"{fv(it['RmsOverMedianGrad'])} | {fv(max(abs(v) for v in lm) if lm else None)} | {fv(at)} |")
        L += ["", "EV of echo 3 by band (all columns; then the sulcus group):", "",
              "| it | " + " | ".join(bn) + " | " + " | ".join(f"sulcus {x}" for x in bn) + " |",
              "|" + "---|" * (1 + 2 * len(bn))]
        for it in run["Iterations"]:
            g = it.get("Groups")
            if g:
                L.append(f"| {it['Iteration']} | " + " | ".join(fv(g["all"]["EV3"][x]) for x in bn) + " | "
                         + " | ".join(fv(g["sulcus"]["EV3"][x]) for x in bn) + " |")
        L.append("")

    def rows_of(label: str, g: dict[str, Any], guards: dict[str, Any]) -> list[str]:
        out_ = []
        for gname in GROUPS:
            q = g[gname]
            sp_ = q["Spread"]
            out_.append(f"| {label} | {gname} | {fv(sp_['EdgeSD'])} | {fv(sp_['BandSD'])} | {fv(sp_['BandShareSD'])} | "
                        f"{fv(sp_.get('Slope'))} | {fv(sp_.get('Rho'))} | {fv(q['EV3']['all'])} | {fv(q['EV1']['all'])} | "
                        f"{q['FoldVoxels']} | {fv(q['GradNorm_p5_p50_p95'])} | {q['NonMonotoneToWM']}/{q['NonMonotoneFullPath']} |")
        return out_

    L += ["## Fields side by side", "",
          "| field | group | SD edge | SD band | SD band/edge | band vs edge slope | ρ | EV3 | EV1 | folds | ǀ∇τǀ p5/p50/p95 | "
          "not monotone to WM/full |", "|" + "---|" * 12]
    for name, r in res["Refs"].items():
        L += rows_of(name, r["Groups"], r["Guards"])
    for name, run in res["Runs"].items():
        for it in run["Iterations"]:
            if it.get("Groups"):
                L += rows_of(f"{name}-it{it['Iteration']}", it["Groups"], it["Guards"])
    L += ["", "EV of echo 3 by band, the references:", "", "| field | group | " + " | ".join(bn) + " |",
          "|" + "---|" * (2 + len(bn))]
    for name, r in res["Refs"].items():
        for gname in GROUPS:
            L.append(f"| {name} | {gname} | " + " | ".join(fv(r["Groups"][gname]["EV3"][x]) for x in bn) + " |")
    if res.get("Direction"):
        L += ["", "## The direction's checks", "",
              "| field | arrival angle at the edge (3D plane, 1.0 mm) p50/p90: all | sulcus | rest | spreading at u = 1, 2, 3: Spearman ρ with s·H | "
              "median area ratio, lowest / highest decile of s·H at u = 2 |", "|---|---|---|---|---|---|"]
        for lab, d_ in res["Direction"].items():
            if not d_:
                continue
            aa = d_["ArrivalAngle"]
            sp_ = d_["Spreading"]
            dec = sp_["u2"]["MedianByDecileOfSH"]
            L.append(f"| {lab} | {fv(aa['all'])} | {fv(aa['sulcus'])} | {fv(aa['rest'])} | "
                     f"{fv([sp_[k]['SpearmanRhoWithSH'] for k in ('u1', 'u2', 'u3')])} | {fv(dec[0])} / {fv(dec[-1])} |")
    ang = {n: v for n, v in res["AngleToN"].items() if v}
    if ang:
        bl = [x["Bin"] for x in next(iter(ang.values()))["all"]["Bins"]]
        L += ["", "## Median angle of ∇τ to n̂ (degrees), over all voxels and by distance to the WM face", "",
              "| field | group | all | " + " | ".join(bl) + " |", "|" + "---|" * (3 + len(bl))]
        for lab, v in ang.items():
            for gname in GROUPS:
                x = v[gname]
                L.append(f"| {lab} | {gname} | {fv(x['Median'])} | " + " | ".join(fv(y["Median"]) for y in x["Bins"]) + " |")
    if res["Missing"]:
        L += ["", "Missing (no columns): " + ", ".join(res["Missing"])]
    (a.out_dir / "d4_measures.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    # ---- figures
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if res["Runs"]:
        panels = (("rms of the shifts on the field", lambda it: it["RmsOnField"]),
                  ("rms of the shifts / median ǀ∇τǀ", lambda it: it["RmsOverMedianGrad"]),
                  ("median ǀ∇τǀ", lambda it: it["Groups"]["all"]["GradNorm_p5_p50_p95"][1] if it.get("Groups") else None),
                  ("median coordinate at the contrast edge",
                   lambda it: it["Groups"]["all"]["MedianAtEdge"] if it.get("Groups") else None),
                  ("SD of the coordinate at the dark band",
                   lambda it: it["Groups"]["all"]["Spread"]["BandSD"] if it.get("Groups") else None),
                  ("ǀδǀ p95, all", lambda it: (it.get("Step_p50_p95") or {}).get("all", [None, None])[1]),
                  ("fold voxels (patch)", lambda it: it["Groups"]["all"]["FoldVoxels"] if it.get("Groups") else None),
                  ("ǀ∇τǀ p95", lambda it: it["Groups"]["all"]["GradNorm_p5_p50_p95"][2] if it.get("Groups") else None),
                  ("EV echo 3, all columns", lambda it: it["Groups"]["all"]["EV3"]["all"] if it.get("Groups") else None),
                  ("EV echo 3, sulcus tenth", lambda it: it["Groups"]["sulcus"]["EV3"]["all"] if it.get("Groups") else None),
                  ("SD of the coordinate at the contrast edge",
                   lambda it: it["Groups"]["all"]["Spread"]["EdgeSD"] if it.get("Groups") else None),
                  ("columns not monotone (full path)",
                   lambda it: it["Groups"]["all"]["NonMonotoneFullPath"] if it.get("Groups") else None))
        fig, axs = plt.subplots(3, 4, figsize=(22, 13))
        for p, (title, fn) in zip(axs.ravel(), panels, strict=False):
            for name, run in res["Runs"].items():
                ks = [it["Iteration"] for it in run["Iterations"]]
                ys = [fn(it) for it in run["Iterations"]]
                p.plot(ks, [np.nan if y is None else y for y in ys], "o-", ms=3, label=name)
            p.set_title(title, fontsize=9)
            p.set_xlabel("iteration")
        axs[0, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(a.out_dir / "d4-curves.png", dpi=70)
        plt.close(fig)

    for spec in a.maps:
        parts = [x.split(":") for x in spec.split("+")]
        cols = DL.load_columns(root / a.ref[0], suffix="-u0")
        t0 = TL.read_field(root / a.ref[0], TL.TAU).astype(np.float64)
        gc = np.asarray(cols.raw["grid_col"], np.int64)
        gu, gv = np.asarray(cols.raw["grid_u"]), np.asarray(cols.raw["grid_v"])
        okc = gc >= 0
        ext = (float(gu[0]), float(gu[-1]), float(gv[0]), float(gv[-1]))
        fields = [(f"{rn} it {k}", root / f"{rn}-it{k}") for rn, ks in parts for k in ks.split(",")]
        if a.d3:
            fields.append((a.d3, root / a.d3))
        fig, axs = plt.subplots(len(fields), len(MAP_DEPTHS), figsize=(5 * len(MAP_DEPTHS), 4.6 * len(fields)), squeeze=False)
        for i, (lab, d) in enumerate(fields):
            dl = TL.read_field(d, TL.TAU).astype(np.float64) - t0
            for j, dp in enumerate(MAP_DEPTHS):
                k = int(np.argmin(np.abs(cols.u - dp)))
                v = DL.trilinear(dl, cols.xyz[:, k].astype(np.float64))
                m = np.full(gc.shape, np.nan)
                m[okc] = v[gc[okc]]
                im = axs[i, j].imshow(m.T, origin="lower", cmap="RdBu_r", vmin=-MAP_RANGE, vmax=MAP_RANGE, extent=ext)
                axs[i, j].set_title(f"{lab}: τ − τ_{a.ref[0]}, u = {dp}", fontsize=9)
                fig.colorbar(im, ax=axs[i, j], shrink=0.8)
        fig.suptitle(f"flat grid of {a.ref[0]}'s columns; colour range ± {MAP_RANGE}", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(a.out_dir / f"d4-maps-{'+'.join(rn for rn, _ in parts)}.png", dpi=70)
        plt.close(fig)


if __name__ == "__main__":
    main()
