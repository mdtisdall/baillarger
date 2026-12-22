"""Work item 5 of docs/plans/patch-outside-in.md, D4: one run of the lagged
solve with the second data form.

    patch_d4.py BOX_DIR SURF_DIR START_DIR D0_DIR OUT_ROOT NAME
        [--mu-t 10] [--mu-n 1] [--nu 1] [--iterations 8] [--columns-suffix=-u0]

START_DIR: the start field (tau.nii.gz, finite on Ω). D0_DIR: D0, whose
columns (columns-end4.4<suffix>) give the domain (patch_d4_lib.
column_domain), the same for every start. SURF_DIR: the surface candidate's
directory of item 2.

An iteration (patch_d4_lib):
1. the gradient-line profiles of the current field at the domain's voxels
   (line_profiles; the field continued two voxels outside the surface as
   patch_columns does);
2. flattening.pair_shifts on the face pairs; per pair the shift and weight
   at the node nearest the first voxel's own u (pair_numbers);
3. one solve (solve_delta: data rows δ(x) − δ(y) = −s_xy on the
   iteration's increment δ, over all pairs with weight > 0; the regularity
   on τ − τ_start, the plan's δ, with the directions of the current field;
   both 0 at the voxels that the surface cuts). With --pairs no-normal the pairs
   within 30° of ∇τ ("normal": the angle between the pair's axis and ∇τ at
   the first voxel) give no data row: both voxels are on nearly one line,
   so their shift is near 0 by construction and the row would only be a
   stiffness along ∇τ. The pairs between 30° and 60° ("between") keep their
   rows and still carry a part of that effect. With --incremental the
   regularity is on the increment instead: each iteration then forgets the
   last one's regularity (the first baseline was run so and drifted);
   With --gauge one more row per level of the current field (nodes every
   0.08 in u, linear weights): W · (the mean of τ − τ_start over the level's
   voxels) = 0, so a level keeps its name on average over the domain. The
   levels' means after the solve are recorded with or without the gauge
   (LevelMeanDelta, on the levels of the field before the iteration);
4. τ ← τ + δ at the domain's voxels. Outside the domain the field is the
   start field plus the continuation of τ − τ_start from the domain through
   Ω by patch_d3_lib.harmonic_fill (the continuation of D3's second
   write-back): the next iteration's lines and the columns traced afterwards
   leave the domain, and the field must not jump at its border. Ω's voxels
   that the fill does not reach keep the start field's value (counted).

A solve that does not converge (CG flag ≠ 0 at CG_MAXITER) ends the run: its
field is not written and no later iteration is made.

Written: OUT_ROOT/NAME-it<k>/tau.nii.gz and run.json for k = 1 … (a τ
candidate's directory, as item 3's scripts read it), OUT_ROOT/NAME/run.json
with every iteration's record, and OUT_ROOT/NAME/domain.nii.gz.

Per iteration: the weighted rms of the shifts before it (√(Σ w s² / Σ w)
over the pairs with weight > 0; also by the pair's direction and by band of
the first voxel's current coordinate, the median weight by band, the median
|s|, the pairs with weight, the share at the ± 0.3 bound), the solve's CG
count, flag and relative residual, |δ| p50 / p95 by band of the start
coordinate (patch_d3_diag.BANDS) and over all, |τ − τ_start| likewise, the
fill's record, seconds. After the last iteration the shifts are computed
once more on the final field ("Final").
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

import patch_columns as PC
import patch_d3_lib as DL
import patch_d4_lib as D4
import patch_lib as PL
import patch_tau_lib as TL
from baillarger import flattening as FG
from patch_d3_diag import BANDS

SMAX = 0.3
DIRS = ("level", "between", "normal")


def pq(x: np.ndarray) -> list[float] | None:
    x = x[np.isfinite(x)]
    return [round(float(v), 5) for v in np.percentile(x, [50, 95])] if x.size else None


def by_band(x: np.ndarray, u: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {"all": pq(x)}
    for lo, hi in BANDS:
        out[f"{lo:g}-{hi:g}"] = pq(x[(u >= lo) & (u < hi)])
    return out


def shift_record(s: np.ndarray, w: np.ndarray, dcls: np.ndarray, ux: np.ndarray) -> dict[str, Any]:
    use = w > 0
    bands = {f"{lo:g}-{hi:g}": use & (ux >= lo) & (ux < hi) for lo, hi in BANDS}

    def rms(m: np.ndarray) -> float | None:
        return round(float(np.sqrt((w[m] * s[m] ** 2).sum() / w[m].sum())), 5) if m.any() else None

    return dict(PairsWithWeight=int(use.sum()), WeightSum=round(float(w[use].sum()), 1),
                WeightedRms=rms(use), WeightedRmsByDirection={DIRS[k]: rms(use & (dcls == k)) for k in range(3)},
                WeightedRmsByBand={b: rms(m) for b, m in bands.items()},
                WeightedRmsByBandNotNormal={b: rms(m & (dcls != 2)) for b, m in bands.items()},
                WeightMedianByBand={b: (round(float(np.median(w[m])), 4) if m.any() else None) for b, m in bands.items()},
                UnweightedRms=round(float(np.sqrt((s[use] ** 2).mean())), 5),
                AbsShiftMedian=round(float(np.median(np.abs(s[use]))), 5),
                ShareAtBound=round(float((np.abs(s[use]) >= SMAX - 1e-6).mean()), 4))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("box_dir", "surf_dir", "start_dir", "d0_dir", "out_root"):
        ap.add_argument(x, type=Path)
    ap.add_argument("name")
    ap.add_argument("--mu-t", type=float, default=10.0)
    ap.add_argument("--mu-n", type=float, default=1.0)
    ap.add_argument("--nu", type=float, default=1.0)
    ap.add_argument("--iterations", type=int, default=8)
    ap.add_argument("--columns-suffix", default="")
    ap.add_argument("--incremental", action="store_true",
                    help="the regularity on each iteration's increment, not on τ − τ_start (the first run's reading)")
    ap.add_argument("--pairs", choices=("all", "no-normal"), default="all",
                    help="no-normal: no data row for a pair whose axis is within 30° of ∇τ at its first voxel")
    ap.add_argument("--gauge", action="store_true", help="D3's gauge in the field: patch_d4_lib.gauge_rows")
    ap.add_argument("--rows", choices=("tau", "mm"), default="tau",
                    help="mm: each data row divided by g_xy, the mean of the current ǀ∇τǀ at the pair's two voxels")
    a = ap.parse_args()
    out = a.out_root / a.name
    run = PL.Run(out, dict(Start=str(a.start_dir), D0=str(a.d0_dir), Form="second", MuT=a.mu_t, MuN=a.mu_n, Nu=a.nu,
                           Iterations=a.iterations, RegularityOn="increment" if a.incremental else "tau - tau_start", DomainMm=D4.DOMAIN_MM, LineHalf=D4.LINE_HALF,
                           LineStep=D4.LINE_STEP, CGRtol=D4.CG_RTOL, CGMaxIter=D4.CG_MAXITER,
                           Gauge=(dict(Bin=D4.GAUGE_BIN, W=D4.GAUGE_W) if a.gauge else None),
                           DataRowsIn=a.rows, Estimator="flattening.pair_shifts", DataPairs=("all face pairs with weight > 0" if a.pairs == "all" else
                                      "face pairs with weight > 0 whose axis is more than 30° from ∇τ at the first voxel"),
                           Outside="start field + patch_d3_lib.harmonic_fill of τ − τ_start from the domain through Ω"))
    box = PL.load_box(a.box_dir)
    surf = TL.load_surface(a.surf_dir, box)
    tstart = TL.read_field(a.start_dir, TL.TAU).astype(np.float64)
    td0 = TL.read_field(a.d0_dir, TL.TAU).astype(np.float64)
    cols = DL.load_columns(a.d0_dir, suffix=a.columns_suffix)
    dom, _, _ = D4.column_domain(td0, cols.xyz, box.vox)
    omega = np.isfinite(tstart)
    if (dom & ~omega).any():
        raise SystemExit("the start field has no value at some voxels of the domain")
    N = int(dom.sum())
    box.save(out / "domain.nii.gz", dom, np.uint8)
    fixed = D4.surface_cut(dom, surf.phi)
    st = D4.stencils(dom)
    pairs, axis = D4.face_pairs(dom)
    u_start = -tstart[dom]
    run.count(DomainVoxels=N, FixedVoxels=int(fixed.sum()), Pairs=len(pairs))
    run.note(f"domain {N:,} voxels, {int(fixed.sum()):,} cut by the surface (δ = 0), {len(pairs):,} face pairs")

    def measure(tau: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        ln = D4.line_profiles(PC.continued("tau", tau, surf), box.echoes, dom, box.vox)
        ps = FG.pair_shifts(ln.F, ln.M, pairs, D4.LINE_STEP)
        s, w = D4.pair_numbers(ps.shift, ps.weight, pairs, ln.j0)
        gx = ln.g[pairs[:, 0]]
        with np.errstate(invalid="ignore", divide="ignore"):
            cosang = np.abs(gx[np.arange(len(pairs)), axis]) / np.linalg.norm(gx, axis=1)
        dcls = np.where(cosang <= 0.5, 0, np.where(cosang >= np.cos(np.radians(30.0)), 2, 1))
        rec = shift_record(s, w, dcls, ln.u0[pairs[:, 0]])
        rec.update(EnergyRef=ps.energy_ref, NodesNotConverged=ln.not_converged,
                   VoxelsWithoutOwnNode=int((~ln.M[np.arange(N), np.clip(ln.j0, 0, ln.M.shape[1] - 1)]).sum()))
        return s, w, ln.g, dcls, rec

    tau = tstart.copy()
    iters: list[dict[str, Any]] = []
    ended = "all iterations made"
    for k in range(1, a.iterations + 1):
        t0 = time.time()
        s, w, g, dcls, rec = measure(tau)
        prev = np.where(fixed, 0.0, tau[dom] - tstart[dom])
        gm = np.linalg.norm(g, axis=1)
        gxy = 0.5 * (gm[pairs[:, 0]] + gm[pairs[:, 1]])
        G, gnodes, gsup = D4.gauge_rows(-tau[dom])
        delta, info = D4.solve_delta(pairs, s, w, st, g, fixed, a.mu_t, a.mu_n, a.nu,
                                     prev=None if a.incremental else prev,
                                     data=(dcls != 2) if a.pairs == "no-normal" else None,
                                     gauge=G if a.gauge else None, scale=gxy if a.rows == "mm" else None)
        info.update(LevelNodes=[round(float(v), 2) for v in gnodes], LevelSupport=[round(float(v), 1) for v in gsup],
                    LevelMeanDelta=[round(float(v), 6) for v in G @ (prev + delta)])
        rec = dict(Iteration=k, ShiftsBefore=rec, Solve=info)
        if not info["Converged"]:
            rec["Seconds"] = round(time.time() - t0, 1)
            iters.append(rec)
            ended = f"iteration {k}: the solve did not converge; its field is not written"
            run.note(ended)
            break
        total = (tau[dom] + delta) - tstart[dom]
        vals = np.full(box.shape, np.nan)
        vals[dom] = total
        filled, finfo = DL.harmonic_fill(vals, dom, omega)
        nofill = omega & ~np.isfinite(filled)
        tau = tstart + np.where(nofill, 0.0, np.nan_to_num(filled))
        tau[~omega] = np.nan
        rec.update(Step_p50_p95=by_band(np.abs(delta), u_start), Total_p50_p95=by_band(np.abs(total), u_start),
                   StepMax=round(float(np.abs(delta).max()), 4), Fill=finfo, OmegaVoxelsNotFilled=int(nofill.sum()),
                   Seconds=round(time.time() - t0, 1))
        iters.append(rec)
        d = a.out_root / f"{a.name}-it{k}"
        TL.write_field(d, TL.TAU, tau, box)
        sub = PL.Run(d, dict(run.rec["Settings"], Iteration=k, Run=str(out)))
        sub.count(**{kk: vv for kk, vv in rec.items() if kk != "Iteration"})
        sub.done()
        run.note(f"it {k}: rms before {rec['ShiftsBefore']['WeightedRms']}, cg {info['CGIterations']} "
                 f"(rel {info['CGRelResidual']:.2e}), |δ| p50/p95 {rec['Step_p50_p95']['all']}, {rec['Seconds']} s")
        run.count(Iterations=iters, Ended=ended)
        run.done()
    final = None
    if ended == "all iterations made":
        _, _, _, _, final = measure(tau)
        run.note(f"final: rms {final['WeightedRms']}")
    run.count(Iterations=iters, Ended=ended, Final=final)
    run.done()


if __name__ == "__main__":
    main()
