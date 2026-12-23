"""Work item 7 of docs/plans/patch-outside-in.md: item 3's columns and measures
on D5's fields, and the tables of both patches beside D0, D2a-wO and D3's one
pass. No fit.

    patch_d5_measures.py columns BOX SURF CAND [CAND ...]
    patch_d5_measures.py tau     ITEM1 ITEM2 FIELDS_SURF SURF_NAME NOISE CAND,CAND,...
    patch_d5_measures.py record  ITEM1 ITEM2 FIELDS SURF_NAME NOISE OUT CAND [CAND ...]
    patch_d5_measures.py tables  OUT_MD NAME=RECORD_DIR:VOXEL_JSON[:VOXEL_JSON...]:ANGLES_JSON [NAME=...]

CAND: a field's directory; a D5 field's holds tau.nii.gz and delta.nii.gz (δ =
τ_D5 − τ_start). FIELDS/SURF_NAME/box/<cand>: the fields beside each other, with
columns/. The scripts of the earlier items do the work; two things in them hold
only for a field that is 0 at the outer surface, and are replaced here, in this
process, for D5's fields alone:

- columns: patch_columns.continued (τ outside the surface = the distance) by
  patch_d5_lib.continued_d5 (the distance + δ at the nearest tissue voxel).
- tau, record: patch_tau_measures.BoxCtx.grad takes the surface's value as 0 in
  the three-point derivative next to the surface; for a D5 field it is δ at
  the voxel itself, the same continuation. Every other field: unchanged.

What stays as it is and reads differently on a D5 field: the unfolded volume
starts at the coordinate 0, so tissue with τ_D5 > 0 is not in it; the thickness
fraction is −τ over −τ at the WM label, so it is not 0 at the surface.

- record: patch_d4_measures.field_record, patch_compare's depths and
  convergence for each field; the two starts against each other
  (patch_compare's definitions) for the pairs in STARTS whose fields are given.
  Writes OUT/record.json.
- tables: one Markdown file, a row per measure and patch, a column per field.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from scipy import stats

import patch_columns as PC
import patch_compare as CP
import patch_d3_rounds as RD
import patch_d4_measures as DM
import patch_d5_lib as D5
import patch_lib as PL
import patch_tau_lib as TL
import patch_tau_measures as TM

STARTS = (("start fields", "D0", "D2a-wO"), ("D3", "D3-D0-e0.2-w2", "D3-wO-e0.2-w2"),
          ("D5, μ = 0", "D5-D0-mu0", "D5-wO-mu0"), ("D5, μ = 10", "D5-D0-mu10", "D5-wO-mu10"))


def columns(argv: list[str]) -> None:
    plain = PC.continued
    for c in argv[2:]:
        delta = TL.read_field(Path(c), D5.DELTA).astype(np.float64)

        def cont(kind: str, f: np.ndarray, surf: Any, delta: np.ndarray = delta) -> np.ndarray:
            PC.continued = plain
            try:
                return D5.continued_d5(f, delta, surf)
            finally:
                PC.continued = cont

        PC.continued = cont
        PC.main([argv[0], argv[1], c])
    PC.continued = plain


def use_delta(dirs: list[Path]) -> None:
    """BoxCtx.grad with δ as the surface's value for the D5 fields in dirs
    (recognised by their values)."""
    known = [(TL.read_field(d), TL.read_field(d, D5.DELTA).astype(np.float64)) for d in dirs if (d / D5.DELTA).exists()]
    plain = TM.BoxCtx.grad

    def grad(self: Any, f: np.ndarray) -> np.ndarray:
        for t, delta in known:
            if t.shape == f.shape and np.array_equal(t, f.astype(np.float32), equal_nan=True):
                fc = f[self.sl].astype(np.float64)
                dom = np.isfinite(fc) & (self.phi_c > 0)
                G = PL.gradient(np.where(dom, fc, np.nan), self.phi_c, dom, self.box.vox,
                                np.where(dom, delta[self.sl], 0.0))  # type: ignore[arg-type]
                return np.asarray(G[tuple(self.pc.T)])
        return plain(self, f)

    TM.BoxCtx.grad = grad  # type: ignore[method-assign]


def tau(argv: list[str]) -> None:
    item1, item2, fields, surf, noise, extra = argv
    names = [x for x in extra.split(",") if x]
    use_delta([Path(fields) / "box" / n for n in names])
    TM.CANDS.extend(names)
    TM.main(Path(item1), Path(item2), Path(fields), surf, Path(noise))


def record(argv: list[str]) -> None:
    item1, item2, fields, noise, out = (Path(argv[i]) for i in (0, 1, 2, 4, 5))
    surf, cands = argv[3], argv[6:]
    root = fields / surf / "box"
    edges = out / "edges"
    edges.mkdir(parents=True, exist_ok=True)
    use_delta([root / c for c in cands])
    DM.context(item1, item2, fields, surf, noise, edges, cands[0])
    W = DM._W
    tm = json.loads((fields / surf / "measures" / "measures.json").read_text())["Boxes"]["box"]["Candidates"]
    rec: dict[str, Any] = {"Columns": len(W["vertex"]), "Fields": {}, "Starts": {}}
    F: dict[str, RD.Field] = {}
    for c in cands:
        r, F[c] = DM.field_record(root / c, edges, W["ctx"], W["sigma"], W["A"], W["b"], W["groups"], W["vgroups"])
        d = CP.depths(root / c, edges / f"{c}.npz")
        ok = np.isfinite(d["edge"]) & np.isfinite(d["band"])
        r["DepthBelowSurface"] = dict(Edge=RD.pq(d["edge"], (5, 50, 95)), Band=RD.pq(d["band"], (5, 50, 95)),
                                      Rho=float(stats.spearmanr(d["edge"][ok], d["band"][ok])[0]))
        r["Convergence"] = CP.convergence(F[c])
        r["Item3"] = {k: tm[c].get(k) for k in ("EVDepthToEdge", "DarkestBand", "Guards", "GradNorm_p5_p50_p95",
                                                "NonMonotoneToWM", "NonMonotoneFullPath", "Starts", "ColumnsWithWMEvent")}
        rec["Fields"][c] = r
        print(c, flush=True)
    for lab, x, y in STARTS:
        if x not in F or y not in F:
            continue
        gx, gy = W["ctx"].grad(F[x].tau), W["ctx"].grad(F[y].tau)
        with np.errstate(invalid="ignore", divide="ignore"):
            cos = (gx * gy).sum(1) / np.linalg.norm(gx, axis=1) / np.linalg.norm(gy, axis=1)
        s: dict[str, Any] = {"angle": RD.pq(np.degrees(np.arccos(np.clip(cos, -1, 1))), (50, 90))}
        for uq in RD.US:
            s[f"u{uq:g}"] = RD.pq(np.linalg.norm(F[x].at(uq) - F[y].at(uq), axis=1), (50, 90))
        s["edge"] = RD.pq(np.linalg.norm(F[x].at(F[x].edge) - F[y].at(F[y].edge), axis=1), (50, 90))
        rec["Starts"][lab] = s
    (out / "record.json").write_text(json.dumps(rec, indent=1, default=float))


def tables(argv: list[str]) -> None:
    P: dict[str, Any] = {}
    for spec in argv[1:]:
        name, rest = spec.split("=", 1)
        d, *vox, ang = rest.split(":")
        v: dict[str, Any] = {}
        for q in vox:
            v.update(json.loads(Path(q).read_text()))
        P[name] = dict(json.loads((Path(d) / "record.json").read_text()), Voxel=v,
                       Angles=json.loads(Path(ang).read_text())["Fields"])
    fields = list(P[next(iter(P))]["Fields"])
    fmt = CP.fmt
    L: list[str] = []

    def table(title: str, cols: list[str], rows: list[tuple[str, Any]]) -> None:
        L.extend([f"### {title}", "", "| measure | patch | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)])
        for lab, fn in rows:
            L.extend(f"| {lab} | {n} | " + " | ".join(str(fn(p, c)) for c in cols) + " |" for n, p in P.items())
        L.append("")

    def vname(p: Any, c: str) -> Any:
        return p["Voxel"].get(c) or p["Voxel"][{"D3-D0-e0.2-w2": "D3-D0", "D3-wO-e0.2-w2": "D3-wO"}[c]]

    sig = [(f"echo {e}, {lab}", f"{s}_echo{e}") for s, lab in (("raw", "raw"), ("dt", "trend removed")) for e in (1, 2, 3)]
    table("Per voxel: explained variance by τ over the whole patch (EV / pooled)", fields,
          [(lab, lambda p, c, k=k: f"{fmt(vname(p, c)['Whole'][k]['EV'])} / {fmt(vname(p, c)['Whole'][k]['EVp'])}") for lab, k in sig]
          + [("voxels", lambda p, c: vname(p, c)["Voxels"]["Voxels"]),
             ("mm to the nearest column sample, p50 / p95 / max",
              lambda p, c: fmt(vname(p, c)["Voxels"]["DistanceToNearestPathSampleMM_p50_p95_max"], 2))])
    table("Per voxel: explained variance within a ball, median over the centres", fields,
          [(f"{lab}, r = {r:g} mm", lambda p, c, k=k, r=r: fmt(vname(p, c)["Balls"][f"r{r:g}_{k}"]["median"]))
           for lab, k in sig for r in (0.5, 1.0, 2.0)])
    depths = list(vname(P[next(iter(P))], fields[0])["Balls"]["r1_raw_echo3"]["by_depth"])
    table("Per voxel: echo 3, raw, r = 1 mm, by the centre's distance from the surface (mm)", fields,
          [(b, lambda p, c, b=b: "{} ({})".format(*((lambda q: (fmt(q["median"]), q["n"]))(
              vname(p, c)["Balls"]["r1_raw_echo3"]["by_depth"][b])))) for b in depths])

    def i3(p: Any, c: str) -> Any:
        return p["Fields"][c]["Item3"]

    def al(p: Any, c: str) -> Any:
        return p["Fields"][c]["Groups"]["all"]

    table("On each field's own columns (item 3's measures)", fields, [
        ("echo 3 EV, raw, to the edge + 0.5", lambda p, c: fmt(i3(p, c)["EVDepthToEdge"]["raw_echo3"]["EV"])),
        ("the same, pooled", lambda p, c: fmt(i3(p, c)["EVDepthToEdge"]["raw_echo3"]["EVp"])),
        ("echo 1 EV, raw, to the edge + 0.5", lambda p, c: fmt(i3(p, c)["EVDepthToEdge"]["raw_echo1"]["EV"])),
        ("echo 3 EV, trend removed, to the edge + 0.5", lambda p, c: fmt(i3(p, c)["EVDepthToEdge"]["dt_echo3"]["EV"])),
        ("the same, pooled", lambda p, c: fmt(i3(p, c)["EVDepthToEdge"]["dt_echo3"]["EVp"])),
        ("SD of the coordinate at the edge", lambda p, c: fmt(al(p, c)["Spread"]["EdgeSD"])),
        ("SD of the coordinate at the band", lambda p, c: fmt(al(p, c)["Spread"]["BandSD"])),
        ("band against edge, slope", lambda p, c: fmt(al(p, c)["Spread"].get("Slope"), 2)),
        ("band against edge, ρ", lambda p, c: fmt(al(p, c)["Spread"].get("Rho"), 2)),
        ("darkest band, pooled minimum (fraction)", lambda p, c: fmt((i3(p, c)["DarkestBand"].get("PooledInteriorMinimum") or {}).get("Fraction"))),
        ("∇τ to n̂, median (cortex mask, c ≥ 0.7), °", lambda p, c: fmt(i3(p, c)["Guards"]["AngleToN"]["Median"], 1)),
        ("∇τ to n̂, p90, °", lambda p, c: fmt(i3(p, c)["Guards"]["AngleToN"]["P90"], 1)),
        ("|∇τ| p5 / p50 / p95", lambda p, c: fmt(i3(p, c)["GradNorm_p5_p50_p95"], 2)),
        ("folds, voxels", lambda p, c: i3(p, c)["Guards"]["FoldVoxels"]),
        ("patch voxels with a gradient", lambda p, c: i3(p, c)["Guards"]["PatchVoxelsWithGradient"]),
        ("columns not monotone to the WM label", lambda p, c: i3(p, c)["NonMonotoneToWM"]["n"]),
        ("columns not monotone, whole path", lambda p, c: i3(p, c)["NonMonotoneFullPath"]["n"]),
        ("columns with a WM entry", lambda p, c: i3(p, c)["ColumnsWithWMEvent"]),
        ("columns with an edge", lambda p, c: p["Fields"][c]["ColumnsWithEdge"]),
        ("starts moved / failed", lambda p, c: f"{i3(p, c)['Starts']['Moved']} / {i3(p, c)['Starts']['Failed']}"),
        ("contrast edge, mm below the surface, p5 / p50 / p95", lambda p, c: fmt(p["Fields"][c]["DepthBelowSurface"]["Edge"], 2)),
        ("dark band, mm below the surface, p5 / p50 / p95", lambda p, c: fmt(p["Fields"][c]["DepthBelowSurface"]["Band"], 2)),
        ("ρ of the two", lambda p, c: fmt(p["Fields"][c]["DepthBelowSurface"]["Rho"], 2)),
    ])
    table("Echo 3 EV (raw) by band of the field's own coordinate", fields,
          [(b, lambda p, c, b=b: fmt(al(p, c)["EV3"][b])) for b in al(P[next(iter(P))], fields[0])["EV3"]])
    table("The direction of the columns (degrees, p5 / p50 / p95 unless said)", fields,
          [("arrival at the edge", lambda p, c: fmt(p["Angles"][c]["Arrival1mm"]["all"], 1)),
           ("the plane's normal, 1.0 against 0.5 mm, p50 / p90", lambda p, c: fmt(p["Angles"][c]["NormalVsNormal_p50_p90"]["all"], 1))]
          + [(f"column to n̂, u {b}", lambda p, c, b=b: fmt(p["Angles"][c]["ToNByBand"][b]["all"], 1))
             for b in P[next(iter(P))]["Angles"][fields[0]]["ToNByBand"]])
    table("Convergence of the columns: a disc triangle's area at u over its area at the surface", fields,
          [(f"u = {uq:g}: {lab}", lambda p, c, k=f"u{uq:g}", q=q: fmt(p["Fields"][c]["Convergence"][k][q], 2))
           for uq in RD.US for lab, q in (("median", "Median"), ("share below 0.1", "ShareBelowTenth"))])
    table("The two starts, D0's side against D2a-wO's (median / p90)", list(P[next(iter(P))]["Starts"]),
          [(lab, lambda p, c, k=k: fmt(p["Starts"][c][k], 1 if k == "angle" else 2))
           for lab, k in (("angle between the gradients, °", "angle"), ("columns' distance at u = 1, mm", "u1"),
                          ("at u = 2", "u2"), ("at u = 3", "u3"), ("at the edge", "edge"))])
    Path(argv[0]).write_text("\n".join(L))


if __name__ == "__main__":
    cmds = {"columns": columns, "tau": tau, "record": record, "tables": tables}
    if len(sys.argv) < 4 or sys.argv[1] not in cmds:
        raise SystemExit(__doc__)
    cmds[sys.argv[1]](sys.argv[2:])
