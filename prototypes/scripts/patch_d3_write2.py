"""Work item 4 of docs/plans/patch-outside-in.md, step K1: D3's second
write-back of a fit that exists (no new fit).

    patch_d3_write2.py BOX_DIR START_DIR FIT_DIR OUT_DIR [--sigma S] [--columns-suffix=-u0]
        [--no-write] --guards ITEM1:ITEM2:ITEM3:SURF

FIT_DIR: a patch_d3.py run (horizons.npz; its tau.nii.gz is the first
write-back). δ at the samples as patch_d3.py: δ = u − λ(u) (τ_D3 − τ_start),
with the start dir's columns (columns-end4.4<suffix>). The second form:
patch_d3_lib.writeback2 with σ = S voxels (default 1.0) on Ω = the voxels
where the start field is finite; τ = τ_start + δ on Ω. Writes OUT_DIR/
tau.nii.gz and run.json (with --no-write: run.json only, the numbers).

Reported, for the first form (FIT_DIR's tau.nii.gz) and the second:
- voxels by source (second form: measured, filled, none in Ω);
- |δ_written − δ_sample| at the valid samples, δ_written read back
  trilinearly (patch_d3_lib.trilinear; a sample with a NaN corner has no
  readback, counted), p50 / p95 / max by the sample's u band
  (patch_d3_diag.BANDS) and over all;
- |∇τ| p5 / p50 / p95 and the fold voxels (∇τ · ĝ_D0 < 0) at the patch
  voxels, by item 3's own stencil and ĝ_D0 (patch_tau_measures.BoxCtx for
  the box named like BOX_DIR, from the roots ITEM1, ITEM2, ITEM3 and the
  surface SURF), so they are item 3's guard numbers.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

import patch_d3_lib as DL
import patch_lib as PL
import patch_tau_lib as TL
from patch_d3_diag import BANDS


def q3(x: np.ndarray) -> list[Any]:
    x = x[np.isfinite(x)]
    return [round(float(v), 5) for v in np.percentile(x, [50, 95, 100])] if x.size else []


def field_stats(tau: np.ndarray, ctx: Any) -> dict[str, Any]:
    """item 3's guards on a field: ∇τ at the patch voxels by item 3's stencil
    (patch_tau_measures.BoxCtx.grad), |∇τ| and the fold voxels (∇τ · ĝ_D0 < 0)."""
    g = ctx.grad(tau)
    gok = np.all(np.isfinite(g), 1)
    both = gok & np.all(np.isfinite(ctx.g), 1)
    dot = np.einsum("ij,ij->i", g[both], ctx.g[both])
    nrm = np.linalg.norm(g[gok], axis=1)
    return dict(PatchVoxels=int(len(g)), PatchVoxelsWithGradient=int(gok.sum()),
                GradNorm_p5_p50_p95=[round(float(v), 4) for v in np.percentile(nrm, [5, 50, 95])],
                FoldVoxels=int((dot < 0).sum()), FoldShare=round(float((dot < 0).mean()), 6),
                FoldN=int(both.sum()))


def readback(dgrid: np.ndarray, xyz: np.ndarray, delta: np.ndarray, u: np.ndarray) -> dict[str, Any]:
    ok = np.isfinite(delta) & np.isfinite(xyz).all(-1)
    rb = DL.trilinear(dgrid, xyz)
    err = np.abs(rb - delta)
    rec: dict[str, Any] = dict(Samples=int(ok.sum()), WithoutReadback=int((ok & ~np.isfinite(rb)).sum()),
                               All_p50_p95_max=q3(err[ok]))
    uu = np.broadcast_to(u[None], delta.shape)
    for lo, hi in ((0.0, 0.08), *BANDS):
        m = ok & (uu >= lo) & (uu < hi)
        rec[f"{lo:g}-{hi:g}"] = q3(err[m])
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("box_dir", "start_dir", "fit_dir", "out_dir"):
        ap.add_argument(x, type=Path)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--columns-suffix", default="")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--guards", required=True)
    a = ap.parse_args()
    run = PL.Run(a.out_dir, dict(Fit=str(a.fit_dir), Start=str(a.start_dir), SigmaVoxels=a.sigma,
                                 MinSmoothedWeight=DL.W2_MIN_WEIGHT, Write=not a.no_write,
                                 Fill="patch_d3_lib.harmonic_fill: 6-neighbour graph Laplacian on Ω's voxels without δ, "
                                      "Dirichlet at the measured voxels, zero flux at Ω's border; "
                                      "scipy.sparse.linalg.cg, diagonal preconditioner"))
    box = PL.load_box(a.box_dir)
    cols = DL.load_columns(a.start_dir, suffix=a.columns_suffix)
    with np.load(a.fit_dir / "horizons.npz") as h:
        z, tau = h["z"], h["tau"]
    lev = DL.levels_of(z, tau, cols.u)
    delta = cols.u[None] - lev
    tstart = TL.read_field(a.start_dir, TL.TAU).astype(np.float64)
    dom = np.isfinite(tstart)
    import patch_tau_measures as TM

    i1, i2, i3, sname = a.guards.split(":")
    ctx = TM.BoxCtx(a.box_dir.name, Path(i1), Path(i2), Path(i3), sname)
    t0 = time.time()
    d2, src, info = DL.writeback2(cols.xyz, delta, dom, a.sigma)
    secs = round(time.time() - t0, 2)
    t2 = tstart + d2
    t1 = TL.read_field(a.fit_dir, TL.TAU).astype(np.float64)
    d1 = t1 - tstart
    run.count(WriteSeconds=secs, Fill=info, DomainVoxels=int(dom.sum()),
              Second=dict(Measured=int((src == 1).sum()), Filled=int((src == 2).sum()),
                          NoneInDomain=int((dom & (src == 0)).sum()),
                          Readback=readback(d2, cols.xyz, delta, cols.u), Field=field_stats(t2, ctx)),
              First=dict(VoxelsWithValue=int(np.isfinite(t1).sum()),
                         Readback=readback(d1, cols.xyz, delta, cols.u), Field=field_stats(t1, ctx)))
    if not a.no_write:
        TL.write_field(a.out_dir, TL.TAU, np.where(dom, t2, np.nan), box)
    run.done()


if __name__ == "__main__":
    main()
