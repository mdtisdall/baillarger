"""Work item 4 of docs/plans/patch-outside-in.md, step G: the prior
preconditioner of patch_d3_lib.fit_smooth, measured. No τ field.

    patch_d3_precond.py START_DIR SHIFTS_RUN OUT_DIR --radius-frac F [--columns-suffix=-u0]
        [--mus 0,0.1,1,10,100,1000] [--line-ref NAME=DIR ...]

START_DIR, COLUMNS_SUFFIX: the columns (patch_d3_lib.load_columns).
SHIFTS_RUN: a D3 run on them whose shifts.npz (pairs, shift, weight) are used
as they are (the shifts do not depend on μ). The domain: the columns with
|uv| ≤ F × the largest |uv| (the disc cut by flat-map radius), the pairs
with both ends in it, the smoothness rows from those pairs.

For each μ, fit_smooth with precond = "prior", with and without the data
rows' mean diagonal (patch_d3_lib.PriorPreconditioner): per outer iteration
the CG count, flag, final relative residual, solve time; the factor's time
and fill (nnz of L + U over the K modes). --line-ref MU=DIR: the r of a
line-preconditioned fit at that μ on the same domain (DIR/horizons.npz, F =
1 only), compared with the prior-preconditioned r (max and rms of the
difference). The process's peak memory is memguard's.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np

import patch_d3_lib as DL


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("start_dir", type=Path)
    ap.add_argument("shifts_run", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--radius-frac", type=float, required=True)
    ap.add_argument("--columns-suffix", default="")
    ap.add_argument("--mus", default="0,0.1,1,10,100,1000")
    ap.add_argument("--line-ref", action="append", default=[])
    ap.add_argument("--no-diag-variant", action="store_true", help="skip the variant without the data diagonal")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    cols = DL.load_columns(a.start_dir, suffix=a.columns_suffix)
    rad = np.linalg.norm(cols.uv, axis=1)
    keep = rad <= a.radius_frac * rad.max() + 1e-9
    idx = np.flatnonzero(keep)
    new = -np.ones(len(keep), np.int64)
    new[idx] = np.arange(idx.size)
    with np.load(a.shifts_run / "shifts.npz") as z:
        pairs, S, W = z["pairs"], z["shift"], z["weight"]
    pk = keep[pairs].all(1)
    pairs_d = new[pairs[pk]]
    S_d, W_d = S[pk], W[pk]
    N = idx.size
    L, nrows = DL.laplacian_rows(pairs_d, N)
    refs = {float(x.split("=")[0]): Path(x.split("=")[1]) for x in a.line_ref}
    rec: dict[str, object] = dict(RadiusFrac=a.radius_frac, RadiusMM=round(float(a.radius_frac * rad.max()), 4),
                                  Columns=int(N), Pairs=int(len(pairs_d)), SmoothnessRows=nrows,
                                  Unknowns=int(N * 56), ShiftsRun=str(a.shifts_run), Runs={})
    for mu in (float(x) for x in a.mus.split(",")):
        for diag in ((True,) if a.no_diag_variant else (True, False)):
            t0 = time.time()
            tau, r, info = DL.fit_smooth(pairs_d, S_d, W_d, N, mu, L, precond="prior", data_diag=diag,
                                         log=lambda s, mu=mu, diag=diag: print(f"μ {mu:g} diag {diag}: {s}",
                                                                                 flush=True))
            out = dict(Seconds=round(time.time() - t0, 2),
                       Outer=[dict(cg=i["cg_iters"], flag=i["cg_flag"], rel=i["cg_rel_residual"],
                                   solve_s=i["solve_seconds"], rms=round(i["weighted_rms_mm"], 5))
                              for i in info],
                       FactorSeconds=info[0].get("factor_seconds"), FactorNNZ=info[0].get("factor_nnz"),
                       FactorMB=round(info[0].get("factor_nnz", 0) * 12 / 1e6, 1),
                       MaxRSSGBsoFar=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 3))
            if diag and mu in refs and a.radius_frac >= 1.0:
                with np.load(refs[mu] / "horizons.npz") as h:
                    rl = h["r"]
                d = r - rl
                out["VsLine"] = dict(Ref=str(refs[mu]), MaxAbs=float(np.abs(d).max()),
                                     RMS=float(np.sqrt(np.mean(d ** 2))))
                print(f"μ {mu:g}: vs line max {np.abs(d).max():.3g}, rms {np.sqrt(np.mean(d**2)):.3g}", flush=True)
            rec["Runs"][f"mu{mu:g}-{'diag' if diag else 'nodiag'}"] = out  # type: ignore[index]
            (a.out_dir / "precond.json").write_text(json.dumps(rec, indent=1))
    print("done")


if __name__ == "__main__":
    main()
