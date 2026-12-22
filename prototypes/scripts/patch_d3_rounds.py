"""Work item 4 of docs/plans/patch-outside-in.md, step L: the rounds'
report ("Rounds: new columns from the result", "The direction's checks").
No fit.

    patch_d3_rounds.py SPEC_JSON OUT_DIR FIG_DIR [--figures]

SPEC_JSON: {"box", "surface", "item1", "item2", "item3", "surf_name",
"orient" (orient-wO.npz: n, c), "starts": {LABEL: [round 0, round 1, ...]}}.
Each round: {"field": dir with tau.nii.gz and columns/columns.npz (item 3's
columns, default rules), "edges": item 3's measures/edges/<letter>_box.npz
for that field}; rounds ≥ 1 also {"fit": the pass (patch_d3.py: horizons,
run.json), "lo": its leave-out fit (--leave-out-in-fit 0.2), "start": the
dir whose columns-end4.4-u0 the pass used (the previous round's field),
"start_edges": that field's edges, "write": the second write-back's dir
(patch_d3_write2.py run.json)}. A round whose files are missing is left
out (listed).

Readings (literal):
- Coordinate u = −τ of the field; a column's point at u: its path (box
  voxels → mm by the box affine) interpolated on u (made non-decreasing
  first); NaN past the column's stop. The contrast edge: edges npz
  edge_depth (item 3's per-column edge). Tangent: the point at u ± 0.08,
  normalised.
- Groups: "sulcus" = the tenth of the disc's columns with the largest s·H,
  H the mean curvature of item 3's band measure (patch_tau_measures.BoxCtx:
  frame.mesh_curvatures, σ 1 mm), s the sign that a sulcus bottom has: the
  sign of the correlation over the disc of H with the concavity
  (mean over the vertices within 1 mm of (x_nb − x_v)·n_out, n_out the mesh
  normal turned so that the D0 column at u = 1 is on its negative side);
  "rest" = the other columns. A patch voxel takes the group of the nearest
  disc vertex (mm).
- Per round k ≥ 1 (and k = 0 where it makes sense):
  - pass r: |r| p50/p95 by λ band (patch_d3_diag.BANDS), reversal columns
    (Δz ≤ 0 anywhere), from the fit's horizons;
  - folds: patch voxels with ∇τ_k·ĝ_D0 < 0 (item 3's stencil and ĝ_D0);
    non-monotone columns (item 3's columns: monotone, monotone_full_path);
  - angle ∇τ_k to ∇τ_(k−1) at the patch voxels (p50/p90), by −τ_(k−1)
    band, and maps at u = 1, 2, 3 (the nearest patch voxel of the column
    point; figure);
  - distance between the round's column and the previous round's column
    from the same vertex at u = 1, 2, 3 and at each one's contrast edge,
    mm, p50/p90/max (maps in the figure);
  - |∇τ_k| p5/p50/p95 at the patch voxels;
  - echo 3 EV (patch_d3_sweep.ev_echo3 on the pass's u0 columns, limit
    from start_edges' limit_depth), and on the left-out columns: leave-out
    fit / full fit / no warp;
  - spread (SD) of u at the contrast edge and at the dark band
    (patch_tau_measures.darkest_band on the round's columns, f · depth_wm),
    band against edge slope and Spearman ρ.
- Between the starts after each round (both present): angle between their
  gradients at the patch voxels (by the first start's −τ band) and the
  distance between their columns from the same vertex at u = 1, 2, 3 and
  the edge.
- Direction's checks (rounds 0, 1 and the last): the arrival angle at the
  contrast edge (tangent against the normal of the least-squares plane
  through the edge points of the columns within 0.5 mm on the flat map,
  ≥ 5 points); the angle of the tangent to n̂ (orient, c ≥ 0.3, nearest
  voxel) at u = 0.5 … 3.5 (maps at 1, 2, 3 in the figure); the spreading:
  each disc triangle's area at u = 1, 2, 3 over its area at u = 0, by decile
  of s·H at the triangle (mean of its vertices), with Spearman ρ.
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
from scipy.spatial import cKDTree

import patch_d3_lib as DL
import patch_lib as PL
import patch_tau_lib as TL
import patch_tau_measures as TM
from patch_d3_diag import BANDS
from patch_d3_sweep import ev_echo3

US = (1.0, 2.0, 3.0)
H_TAN = 0.08
GROUPS = ("all", "sulcus", "rest")


def pq(x: np.ndarray, q: tuple[float, ...] = (50, 90, 100)) -> Any:
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)]
    return [round(float(v), 4) for v in np.percentile(x, q)] if x.size else None


class Field:
    def __init__(self, d: Path, edges: Path, A: np.ndarray, b: np.ndarray) -> None:
        z = np.load(Path(d) / "columns" / "columns.npz")
        self.z = {k: z[k] for k in z.files}
        self.vertex = np.asarray(self.z["vertex"], np.int64)
        coord = np.asarray(self.z["coord"], np.float64)
        stop = np.asarray(self.z["stop"], np.int64)
        after = np.arange(coord.shape[1])[None] > stop[:, None]
        u = -coord
        u[after] = np.nan
        self.u = np.fmax.accumulate(np.where(np.isfinite(u), u, -np.inf), axis=1)
        self.u[~np.isfinite(u)] = np.nan
        self.p = np.asarray(self.z["path"], np.float64) @ A.T + b
        with np.load(edges) as ze:
            self.edge = np.asarray(ze["edge_depth"], np.float64)
            self.limit = np.asarray(ze["limit_depth"], np.float64)
        self.tau = TL.read_field(Path(d), TL.TAU).astype(np.float64)
        _, fmin, _ = TM.darkest_band(self.z, np.zeros(int(self.vertex.max()) + 1))
        self.band = fmin * np.asarray(self.z["depth_wm"], np.float64)

    def at(self, uq: np.ndarray) -> np.ndarray:
        """(N, 3) mm, the column point at u = uq (N,) or scalar."""
        uq = np.broadcast_to(np.asarray(uq, np.float64), (len(self.u),))
        out = np.full((len(self.u), 3), np.nan)
        for c in range(len(self.u)):
            ok = np.isfinite(self.u[c])
            if ok.sum() < 2 or not np.isfinite(uq[c]):
                continue
            uu = self.u[c][ok]
            if uq[c] < uu[0] or uq[c] > uu[-1]:
                continue
            for a in range(3):
                out[c, a] = np.interp(uq[c], uu, self.p[c][ok][:, a])
        return out

    def tangent(self, uq: np.ndarray) -> np.ndarray:
        uq = np.broadcast_to(np.asarray(uq, np.float64), (len(self.u),))
        t = self.at(uq + H_TAN) - self.at(np.maximum(uq - H_TAN, 0.0))
        n = np.linalg.norm(t, axis=1, keepdims=True)
        out: np.ndarray = t / np.where(n > 0, n, np.nan)
        return out


def by_group(fn: Any, groups: dict[str, np.ndarray]) -> dict[str, Any]:
    return {g: fn(m) for g, m in groups.items()}


def spread_rec(edge: np.ndarray, band: np.ndarray, m: np.ndarray) -> dict[str, Any]:
    e, b = edge[m], band[m]
    both = np.isfinite(e) & np.isfinite(b)
    rec: dict[str, Any] = dict(EdgeSD=round(float(np.nanstd(e)), 4), BandSD=round(float(np.nanstd(b)), 4),
                               n=int(both.sum()))
    if both.sum() >= 3:
        rho, _ = stats.spearmanr(b[both], e[both])
        rec.update(Slope=round(float(np.polyfit(e[both], b[both], 1)[0]), 4), Rho=round(float(rho), 4))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("fig_dir", type=Path)
    ap.add_argument("--figures", action="store_true")
    a = ap.parse_args()
    sp = json.loads(a.spec.read_text())
    a.out_dir.mkdir(parents=True, exist_ok=True)
    box = PL.load_box(Path(sp["box"]))
    ctx = TM.BoxCtx(Path(sp["box"]).name, Path(sp["item1"]), Path(sp["item2"]), Path(sp["item3"]), sp["surf_name"])
    surf = ctx.surf
    A, b = surf.to_mm_A, surf.to_mm_b
    with np.load(sp["orient"]) as zo:
        on, oc = zo["n"], zo["c"]
    # fields present
    F: dict[str, list[Field | None]] = {}
    R: dict[str, list[dict[str, Any]]] = {}
    missing: list[str] = []
    for lab, rounds in sp["starts"].items():
        F[lab] = []
        R[lab] = rounds
        for k, rd in enumerate(rounds):
            need = [Path(rd["field"]) / "columns" / "columns.npz", Path(rd["edges"])]
            if k:
                need += [Path(rd["fit"]) / "horizons.npz", Path(rd["write"]) / "run.json"]
            if all(p.exists() for p in need):
                F[lab].append(Field(Path(rd["field"]), Path(rd["edges"]), A, b))
            else:
                missing.append(f"{lab} round {k}")
                break
    labs = list(F)
    f00 = F[labs[0]][0]
    assert f00 is not None
    vert = f00.vertex
    N = len(vert)
    for lab in labs:
        for f in F[lab]:
            assert f is not None and np.array_equal(f.vertex, vert), "columns differ in their vertices"
    # sulcus group
    s = TM.SL.read_surface(Path(sp["item2"]) / Path(sp["box"]).name / sp["surf_name"], box)
    nrm = np.asarray(s.normals, np.float64)
    V = s.V_mm
    p1 = f00.at(np.full(N, 1.0))
    d1 = p1 - f00.p[:, 0]
    sgn_n = -1.0 if np.nanmedian((d1 * nrm[vert]).sum(1)) > 0 else 1.0
    nout = nrm * sgn_n
    tree = cKDTree(V)
    nb = tree.query_ball_point(V[vert], 1.0)
    conc = np.array([np.mean(((V[j] - V[v]) * nout[v]).sum(1)) for v, j in zip(vert, nb)])
    H = ctx.H[vert]
    rho_hc, _ = stats.spearmanr(H, conc)
    sH = np.sign(rho_hc) * H
    sul = sH >= np.percentile(sH, 90)
    groups = {"all": np.ones(N, bool), "sulcus": sul, "rest": ~sul}
    # voxel groups
    pv_mm = ctx.pijk.astype(np.float64) @ A.T + b
    _, near = cKDTree(V[vert]).query(pv_mm)
    vg = {"all": np.ones(len(pv_mm), bool), "sulcus": sul[near], "rest": ~sul[near]}
    res: dict[str, Any] = dict(Missing=missing, Sulcus=dict(Columns=int(sul.sum()), SignOfH=float(np.sign(rho_hc)),
                                                            RhoHConcavity=round(float(rho_hc), 4),
                                                            NormalTurned=sgn_n < 0),
                               Rounds={}, Between={}, Direction={})
    pidx = -np.ones(box.shape, np.int64)
    pidx[tuple(ctx.pijk.T)] = np.arange(len(ctx.pijk))

    def vox_at(P: np.ndarray, arr: np.ndarray) -> np.ndarray:
        """arr (n_patch,) at the nearest patch voxel of points P (N, 3) mm."""
        out = np.full(len(P), np.nan)
        ok = np.isfinite(P).all(1)
        ijk = np.zeros((len(P), 3), np.int64)
        ijk[ok] = np.rint(surf.to_vox(P[ok])).astype(np.int64)
        inb = ok & (ijk >= 0).all(1) & (ijk < np.array(box.shape)).all(1)
        j = np.full(len(P), -1)
        j[inb] = pidx[tuple(ijk[inb].T)]
        out[j >= 0] = arr[j[j >= 0]]
        return out

    def grads(f: Field) -> np.ndarray:
        out: np.ndarray = ctx.grad(f.tau)
        return out

    def angle(g1: np.ndarray, g0: np.ndarray) -> np.ndarray:
        n1, n0 = np.linalg.norm(g1, axis=1), np.linalg.norm(g0, axis=1)
        c = (g1 * g0).sum(1) / (n1 * n0)
        return np.degrees(np.arccos(np.clip(c, -1, 1)))

    def dist_rec(fa: Field, fb: Field) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        rec: dict[str, Any] = {}
        maps: dict[str, np.ndarray] = {}
        for uq in US:
            d = np.linalg.norm(fa.at(np.full(N, uq)) - fb.at(np.full(N, uq)), axis=1)
            rec[f"u{uq:g}"] = by_group(lambda m, d=d: pq(d[m]), groups)
            maps[f"u{uq:g}"] = d
        d = np.linalg.norm(fa.at(fa.edge) - fb.at(fb.edge), axis=1)
        rec["edge"] = by_group(lambda m: pq(d[m]), groups)
        maps["edge"] = d
        return rec, maps

    G: dict[str, list[np.ndarray]] = {lab: [grads(f) for f in F[lab] if f is not None] for lab in labs}
    maps_rr: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    for lab in labs:
        maps_rr[lab] = {}
        out: list[dict[str, Any]] = []
        for k, f in enumerate(F[lab]):
            assert f is not None
            g = G[lab][k]
            gok = np.all(np.isfinite(g), 1)
            gn = np.linalg.norm(g, axis=1)
            both = gok & np.all(np.isfinite(ctx.g), 1)
            fold = np.zeros(len(g), bool)
            fold[both] = (g[both] * ctx.g[both]).sum(1) < 0
            rec: dict[str, Any] = dict(
                Round=k,
                GradNorm_p5_p50_p95=by_group(lambda m: pq(gn[m & gok], (5, 50, 95)), vg),
                FoldVoxels=by_group(lambda m: int((fold & m).sum()), vg),
                NonMonotoneToWM=by_group(lambda m: int((~f.z["monotone"].astype(bool) & m).sum()), groups),
                NonMonotoneFullPath=by_group(lambda m: int((~f.z["monotone_full_path"].astype(bool) & m).sum()), groups),
                Spread=by_group(lambda m: spread_rec(f.edge, f.band, m), groups),
                ColumnsWithEdge=int(np.isfinite(f.edge).sum()))
            if k:
                rd = R[lab][k]
                fp = F[lab][k - 1]
                assert fp is not None
                with np.load(Path(rd["fit"]) / "horizons.npz") as h:
                    z, tau, r = h["z"], h["tau"], h["r"]
                fvert = np.asarray(np.load(Path(rd["start"]) / "columns-end4.4-u0" / "columns.npz")["vertex"], np.int64)
                vi = {int(v): i for i, v in enumerate(vert)}
                fm = np.array([vi[int(v)] for v in fvert])
                fgroups = {gname: m[fm] for gname, m in groups.items()}
                rec["PassAbsR_p50_p95"] = {f"{lo:g}-{hi:g}": by_group(
                    lambda m, lo=lo, hi=hi: pq(np.abs(r[m][:, (tau >= lo) & (tau < hi)]), (50, 95)), fgroups)
                    for lo, hi in BANDS}
                rev = (np.diff(z, axis=1) <= 0).any(1)
                rec["ReversalColumns"] = by_group(lambda m: int((rev & m).sum()), fgroups)
                fr = json.loads((Path(rd["fit"]) / "run.json").read_text())["Counts"]["FitInfo"]
                rec["FitCG"] = [i["cg_iters"] for i in fr]
                rec["FitCGFlag"] = [i["cg_flag"] for i in fr]
                wr = json.loads((Path(rd["write"]) / "run.json").read_text())["Counts"]
                rec["Write"] = dict(Measured=wr["Second"]["Measured"], Filled=wr["Second"]["Filled"],
                                    NoneInDomain=wr["Second"]["NoneInDomain"],
                                    ReadbackAll=wr["Second"]["Readback"]["All_p50_p95_max"],
                                    FoldVoxelsItem3=wr["Second"]["Field"]["FoldVoxels"])
                gp = G[lab][k - 1]
                ang = angle(g, gp)
                dep = -fp.tau[tuple(ctx.pijk.T)]
                rec["AngleToPrevious"] = by_group(lambda m: pq(ang[m], (50, 90)), vg)
                rec["AngleToPreviousByBand"] = {f"{lo:g}-{hi:g}": pq(ang[(dep >= lo) & (dep < hi)], (50, 90))
                                                for lo, hi in BANDS}
                rec["DistanceToPrevious"], maps_rr[lab][k] = dist_rec(f, fp)
                for uq in US:
                    maps_rr[lab][k][f"ang{uq:g}"] = vox_at(f.at(np.full(N, uq)), ang)
                cols = DL.load_columns(Path(rd["start"]), suffix="-u0")
                with np.load(rd["start_edges"]) as ze:
                    lim3 = np.asarray(ze["limit_depth"], np.float64)
                lim = lim3[fm]
                e3 = np.where(cols.valid, cols.echoes[..., 2], np.nan)
                ns = np.full(len(e3), e3.shape[1])
                rec["Echo3"] = by_group(lambda m: ev_echo3(e3[m], ns[m], z[m], tau, lim[m])["All"],
                                        fgroups)
                lo_dir = Path(rd["lo"])
                if (lo_dir / "horizons.npz").exists():
                    with np.load(lo_dir / "horizons.npz") as h:
                        zl, lo_m = h["z"], h["left_out"].astype(bool)
                    z0 = np.broadcast_to(tau[None], z.shape)
                    rec["LeftOut"] = by_group(lambda m: dict(
                        n=int((lo_m & m).sum()),
                        LeaveOutFit=ev_echo3(e3[lo_m & m], ns[lo_m & m], zl[lo_m & m], tau, lim[lo_m & m])["All"]["EV"],
                        FullFit=ev_echo3(e3[lo_m & m], ns[lo_m & m], z[lo_m & m], tau, lim[lo_m & m])["All"]["EV"],
                        NoWarp=ev_echo3(e3[lo_m & m], ns[lo_m & m], np.ascontiguousarray(z0[lo_m & m]), tau,
                                        lim[lo_m & m])["All"]["EV"]), fgroups)
            out.append(rec)
        res["Rounds"][lab] = out
    # between starts
    maps_bt: dict[int, np.ndarray] = {}
    if len(labs) >= 2:
        la, lb = labs[0], labs[1]
        for k in range(min(len(F[la]), len(F[lb]))):
            fa, fb = F[la][k], F[lb][k]
            assert fa is not None and fb is not None
            ang = angle(G[la][k], G[lb][k])
            dep = -fa.tau[tuple(ctx.pijk.T)]
            dr, dm = dist_rec(fa, fb)
            maps_bt[k] = dm["u3"]
            res["Between"][str(k)] = dict(Angle=by_group(lambda m: pq(ang[m], (50, 90)), vg),
                                          AngleByBand={f"{lo:g}-{hi:g}": pq(ang[(dep >= lo) & (dep < hi)], (50, 90))
                                                       for lo, hi in BANDS},
                                          Distance=dr)
    # direction's checks
    uv = np.asarray(f00.z["uv"], np.float64)
    nb_uv = cKDTree(uv).query_ball_point(uv, 0.5)
    F_tri = s.F
    col_of = -np.ones(len(V), np.int64)
    col_of[vert] = np.arange(N)
    tri = col_of[F_tri]
    tri = tri[(tri >= 0).all(1)]
    sH_tri = sH[tri].mean(1)
    dir_maps: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    for lab in labs:
        ks = sorted({0, 1, len(F[lab]) - 1})
        res["Direction"][lab] = {}
        dir_maps[lab] = {}
        for k in ks:
            f = F[lab][k]
            assert f is not None
            E = f.at(f.edge)
            T = f.tangent(f.edge)
            arr = np.full(N, np.nan)
            for c in range(N):
                j = [i for i in nb_uv[c] if np.isfinite(E[i]).all()]
                if len(j) < 5 or not (np.isfinite(T[c]).all()):
                    continue
                P = E[j] - E[j].mean(0)
                nvec = np.linalg.svd(P, full_matrices=False)[2][-1]
                arr[c] = np.degrees(np.arccos(min(1.0, abs(float(T[c] @ nvec)))))
            rec = dict(ArrivalAngle=by_group(lambda m: pq(arr[m], (50, 90)), groups))
            dm: dict[str, np.ndarray] = {"arrival": arr}
            tn: dict[str, Any] = {}
            for uq in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
                P = f.at(np.full(N, uq))
                T = f.tangent(np.full(N, uq))
                ok = np.isfinite(P).all(1) & np.isfinite(T).all(1)
                ijk = np.zeros((N, 3), np.int64)
                ijk[ok] = np.rint(surf.to_vox(P[ok])).astype(np.int64)
                ok &= (ijk >= 0).all(1) & (ijk < np.array(box.shape)).all(1)
                nn = np.full((N, 3), np.nan)
                cc = np.full(N, np.nan)
                nn[ok] = on[tuple(ijk[ok].T)]
                cc[ok] = oc[tuple(ijk[ok].T)]
                nl = np.linalg.norm(nn, axis=1)
                use = ok & (cc >= 0.3) & (nl > 0)
                ang = np.full(N, np.nan)
                ang[use] = np.degrees(np.arccos(np.clip(np.abs((T[use] * nn[use]).sum(1)) / nl[use], 0, 1)))
                tn[f"u{uq:g}"] = by_group(lambda m, ang=ang: pq(ang[m], (50, 90)), groups)
                if uq in US:
                    dm[f"tn{uq:g}"] = ang
            rec["TangentToNhat"] = tn
            P0 = f.p[:, 0]
            a0 = 0.5 * np.linalg.norm(np.cross(P0[tri[:, 1]] - P0[tri[:, 0]], P0[tri[:, 2]] - P0[tri[:, 0]]), axis=1)
            sp_rec: dict[str, Any] = {}
            dec = np.digitize(sH_tri, np.percentile(sH_tri, np.arange(10, 100, 10)))
            for uq in US:
                P = f.at(np.full(N, uq))
                au = 0.5 * np.linalg.norm(np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]]), axis=1)
                ratio = au / a0
                ok = np.isfinite(ratio) & (a0 > 0)
                rho, _ = stats.spearmanr(sH_tri[ok], ratio[ok])
                sp_rec[f"u{uq:g}"] = dict(Triangles=int(ok.sum()), SpearmanRhoWithSH=round(float(rho), 4),
                                          MedianByDecileOfSH=[round(float(np.median(ratio[ok & (dec == i)])), 4)
                                                              for i in range(10)])
            rec["Spreading"] = sp_rec
            res["Direction"][lab][str(k)] = rec
            dir_maps[lab][k] = dm
    (a.out_dir / "rounds.json").write_text(json.dumps(res, indent=1))
    print("rounds", {lab: len(F[lab]) for lab in labs}, "missing", missing, flush=True)
    if not a.figures:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a.fig_dir.mkdir(parents=True, exist_ok=True)
    gu, gv, gc = f00.z["grid_u"], f00.z["grid_v"], f00.z["grid_col"]
    ext = (gu[0] - 0.08, gu[-1] + 0.08, gv[0] - 0.08, gv[-1] + 0.08)

    def img(x: np.ndarray) -> np.ndarray:
        return np.where(gc >= 0, x[np.maximum(gc, 0)], np.nan).T

    # between-start distance at u = 3, rounds 0, 1, last
    ks = sorted({0, 1, max(maps_bt)}) if maps_bt else []
    if ks:
        vm = max(float(np.nanpercentile(maps_bt[k], 99)) for k in ks)
        fig, ax = plt.subplots(1, len(ks), figsize=(4.6 * len(ks), 4), constrained_layout=True, squeeze=False)
        for i, k in enumerate(ks):
            im = ax[0, i].imshow(img(maps_bt[k]), origin="lower", cmap="magma", vmin=0, vmax=vm, extent=ext)
            ax[0, i].set_title(f"round {k}: |column {labs[0]} − column {labs[1]}| at u = 3 (mm)", fontsize=8)
            fig.colorbar(im, ax=ax[0, i], shrink=0.8)
        fig.savefig(a.fig_dir / "d3-rounds-between-u3.png", dpi=70)
        plt.close(fig)
    # round-to-round maps
    for lab in labs:
        kk = sorted(maps_rr[lab])
        if not kk:
            continue
        keys = ["u1", "u2", "u3", "edge", "ang1", "ang2", "ang3"]
        fig, ax = plt.subplots(len(kk), len(keys), figsize=(3.2 * len(keys), 3 * len(kk)), constrained_layout=True,
                               squeeze=False)
        for i, k in enumerate(kk):
            for j, key in enumerate(keys):
                x = maps_rr[lab][k][key]
                vm = float(np.nanpercentile(x, 99)) if np.isfinite(x).any() else 1.0
                im = ax[i, j].imshow(img(x), origin="lower", cmap="magma", vmin=0, vmax=vm, extent=ext)
                ttl = (f"distance to round {k - 1} at {key}" if not key.startswith("ang")
                       else f"∠∇τ to round {k - 1} at u = {key[3:]} (deg)")
                ax[i, j].set_title(f"{lab} round {k}: {ttl}", fontsize=7)
                fig.colorbar(im, ax=ax[i, j], shrink=0.7)
        fig.savefig(a.fig_dir / f"d3-rounds-{lab}-maps.png", dpi=60)
        plt.close(fig)
        # direction maps
        kd = sorted(dir_maps[lab])
        keys = ["arrival", "tn1", "tn2", "tn3"]
        fig, ax = plt.subplots(len(kd), len(keys), figsize=(3.6 * len(keys), 3.2 * len(kd)), constrained_layout=True,
                               squeeze=False)
        for i, k in enumerate(kd):
            for j, key in enumerate(keys):
                im = ax[i, j].imshow(img(dir_maps[lab][k][key]), origin="lower", cmap="viridis", vmin=0, vmax=30,
                                     extent=ext)
                ttl = "arrival angle at the edge" if key == "arrival" else f"∠ tangent to n̂ at u = {key[2:]}"
                ax[i, j].set_title(f"{lab} round {k}: {ttl} (deg)", fontsize=7)
                fig.colorbar(im, ax=ax[i, j], shrink=0.7)
        fig.savefig(a.fig_dir / f"d3-rounds-{lab}-direction.png", dpi=60)
        plt.close(fig)
    # curves against the round
    series = [("folds", lambda r: r["FoldVoxels"]["all"]), ("reversal columns", lambda r: r.get("ReversalColumns", {}).get("all")),
              ("|∇τ| p95", lambda r: r["GradNorm_p5_p50_p95"]["all"][2]),
              ("∠ to previous p50", lambda r: (r.get("AngleToPrevious") or {}).get("all", [None])[0]),
              ("distance to previous at u = 3, p50", lambda r: ((r.get("DistanceToPrevious") or {}).get("u3") or {}).get("all", [None])[0]),
              ("echo 3 EV", lambda r: ((r.get("Echo3") or {}).get("all") or {}).get("EV")),
              ("edge SD", lambda r: r["Spread"]["all"]["EdgeSD"]), ("band SD", lambda r: r["Spread"]["all"]["BandSD"])]
    fig, ax = plt.subplots(2, 5, figsize=(20, 7), constrained_layout=True)
    for i, (name, fn) in enumerate(series):
        axx = ax.flat[i]
        for lab in labs:
            y = [fn(r) for r in res["Rounds"][lab]]
            x = [r["Round"] for r in res["Rounds"][lab]]
            axx.plot([xi for xi, yi in zip(x, y) if yi is not None], [yi for yi in y if yi is not None], "o-", label=lab)
        axx.set_title(name, fontsize=9)
        axx.set_xlabel("round")
        axx.legend(fontsize=7)
    bt = res["Between"]
    if bt:
        kk2 = sorted(int(k) for k in bt)
        ax.flat[8].plot(kk2, [bt[str(k)]["Angle"]["all"][0] for k in kk2], "o-")
        ax.flat[8].set_title(f"∠∇τ {labs[0]} vs {labs[1]}, p50 (deg)", fontsize=9)
        for uq in US:
            ax.flat[9].plot(kk2, [bt[str(k)]["Distance"][f"u{uq:g}"]["all"][0] for k in kk2], "o-", label=f"u = {uq:g}")
        ax.flat[9].set_title(f"|column {labs[0]} − {labs[1]}| p50 (mm)", fontsize=9)
        ax.flat[9].legend(fontsize=7)
    fig.savefig(a.fig_dir / "d3-rounds-curves.png", dpi=70)
    plt.close(fig)
    print("figures done")


if __name__ == "__main__":
    main()
