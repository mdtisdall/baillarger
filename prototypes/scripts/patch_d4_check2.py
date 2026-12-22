"""Work item 5 of docs/plans/patch-outside-in.md, D4's check of the second
data form (step 1b), before any solver: D3's shift estimator between the
gradient-line profiles of face-neighbour voxels, against D3's one-pass
correction.

    patch_d4_check2.py BOX_DIR SURF_DIR START_DIR D3_DIR FIT_DIR OUT_DIR
        [--d0-dir DIR] [--columns-suffix=-u0]

SURF_DIR: the surface candidate's directory of item 2 (for the field's
continuation outside the surface). START_DIR: the start field. D0's columns
(--d0-dir, default START_DIR; columns-end4.4<suffix>) give the domain
(patch_d4_lib.column_domain) and the flat map. D3_DIR, FIT_DIR as
patch_d4_check.py: δ_D3 = τ(D3_DIR) − τ(START_DIR) at the voxels where D3's
second write-back was measured.

What is computed (patch_d4_lib, second form):
- per voxel of the domain, each feature against u = −τ along the gradient
  line of the start field through the voxel, on the common nodes u = 0.04 j
  within 0.8 of the voxel's own u (line_profiles; δ_D3 is read at the same
  points);
- per pair (x, y) of face neighbours in the domain: flattening.pair_shifts
  (flatten.shifts and flatten.pair_weights as they are: sig_d 0.16, sig_w
  0.32, smax 0.3, the energy reference the median over the valid samples of
  all pairs) on the two profiles, with the voxels in the place of columns.
  s_xy(u) is flatten.shifts' shift: f_y(u + s) ≈ f_x(u), u the depth. One
  number per pair: the shift and the weight at the node nearest x's own u.

Compared, per pair with weight > 0 and δ_D3 at both voxels:
- "voxels": s_xy against δ_D3(x) − δ_D3(y) at the two voxels;
- "lines": s_xy against δ_D3 on x's line at x's node − δ_D3 on y's line at
  that node + s_xy (the two places that the shift compares; for a pair
  along ∇τ the two voxels are on nearly one line, and their own δ_D3
  differ by the stretch while the shift compares a line with itself).
Weighted correlation and slope (s on the difference), by band of x's u
(patch_d3_diag.BANDS) and by the pair's direction: the angle between the
pair's axis and ∇τ at x ≥ 60° ("level"), ≤ 30° ("normal"), else "between".
The sign convention is found from the level pairs' weighted correlation and
recorded (SignFound: s ≈ SignFound · (δ_D3(x) − δ_D3(y))).

Chains (CHAIN_PAIRS pairs along one grid axis, all "level", every voxel
within CHAIN_BAND of u = CHAIN_DEPTH and with δ_D3): the CHAIN_N chains with
the largest |δ_D3(first) − δ_D3(last)|, their middles at least CHAIN_APART_MM
apart on the flat map. For each: the shifts summed with the coordinate
carried along (u_{i+1} = u_i + s_i(u_i), from the first voxel's node), the
plain sum of the pairs' own numbers, and from D3: the depth on the last
voxel's line that has the level of the first voxel's node (the u with
u − δ_D3(u) equal on both lines) less that node's u, and δ_D3(first) −
δ_D3(last) at the voxels.

A reading aid (not the solver): the least-squares δ from the level pairs
alone, rows √w (δ(x) − δ(y) − SignFound · s_xy), with the ridge RIDGE ×
the mean weight on δ; CG on the normal equations. Drawn on the flat grid at
MAP_DEPTHS beside δ_D3, each less its mean over the cells that have both.

Written to OUT_DIR: run.json, check2.md, check2-maps.png, check2-chains.png,
ls_delta.nii.gz, domain.nii.gz.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg

import patch_columns as PC
import patch_d3_lib as DL
import patch_d4_lib as D4
import patch_lib as PL
import patch_tau_lib as TL
from baillarger import flatten as FL
from baillarger import flattening as FG
from patch_d3_diag import BANDS
from patch_d4_check import wstats

MAP_DEPTHS = (1.2, 2.0, 2.8)
MAP_RANGE = 0.4
CHAIN_DEPTH = 2.8
CHAIN_BAND = 0.4
CHAIN_PAIRS = 18
CHAIN_N = 4
CHAIN_APART_MM = 1.0
RIDGE = 0.01
SMAX = 0.3
DIRS = ("level", "between", "normal")


def at_index(a: np.ndarray, rows: np.ndarray, q: np.ndarray) -> np.ndarray:
    """a[rows] (P, n) read at the fractional indices q (P,), linear; NaN outside."""
    v, ins = FL.interp_last(np.asarray(a[rows], np.float64), q[:, None])
    out: np.ndarray = np.where(ins[:, 0], v[:, 0], np.nan)
    return out


def level_depth(u: np.ndarray, d_line: np.ndarray, lam0: float) -> float:
    """The u on a line with u − δ_D3(u) = lam0 (linear between the nodes
    that have δ_D3; NaN if lam0 is outside them)."""
    ok = np.isfinite(d_line)
    if ok.sum() < 2:
        return float("nan")
    lam = (u - d_line)[ok]
    if lam0 < lam.min() or lam0 > lam.max():
        return float("nan")
    o = np.argsort(lam)
    return float(np.interp(lam0, lam[o], u[ok][o]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("box_dir", "surf_dir", "start_dir", "d3_dir", "fit_dir", "out_dir"):
        ap.add_argument(x, type=Path)
    ap.add_argument("--d0-dir", type=Path, default=None)
    ap.add_argument("--columns-suffix", default="")
    a = ap.parse_args()
    d0_dir = a.d0_dir or a.start_dir
    run = PL.Run(a.out_dir, dict(Start=str(a.start_dir), D0=str(d0_dir), D3=str(a.d3_dir), Fit=str(a.fit_dir),
                                 DomainMm=D4.DOMAIN_MM, LineHalf=D4.LINE_HALF, LineStep=D4.LINE_STEP,
                                 LineTol=D4.LINE_TOL, Newton=D4.NEWTON, Estimator="flattening.pair_shifts",
                                 ChainDepth=CHAIN_DEPTH, ChainBand=CHAIN_BAND, ChainPairs=CHAIN_PAIRS,
                                 Ridge=RIDGE, MapDepths=list(MAP_DEPTHS)))
    box = PL.load_box(a.box_dir)
    surf = TL.load_surface(a.surf_dir, box)
    tstart = TL.read_field(a.start_dir, TL.TAU).astype(np.float64)
    td0 = TL.read_field(d0_dir, TL.TAU).astype(np.float64)
    cols = DL.load_columns(d0_dir, suffix=a.columns_suffix)
    dom, vcol, vk = D4.column_domain(td0, cols.xyz, box.vox)
    dom_ok = dom & np.isfinite(tstart)
    if int(dom_ok.sum()) != int(dom.sum()):
        raise SystemExit("the start field has no value at some voxels of the domain")
    N = int(dom.sum())
    box.save(a.out_dir / "domain.nii.gz", dom, np.uint8)
    run.note(f"domain: {N:,} voxels")

    # δ_D3 at the measured voxels (as patch_d4_check.py)
    with np.load(a.fit_dir / "horizons.npz") as h:
        z, lam = h["z"], h["tau"]
    delta_s = cols.u[None] - DL.levels_of(z, lam, cols.u)
    sig_w = float(json.loads((a.d3_dir / "run.json").read_text())["Settings"]["SigmaVoxels"])
    _, den = DL.splat_sums(cols.xyz, delta_s, box.shape)
    measured = np.isfinite(tstart) & (gaussian_filter(den, sig_w) >= DL.W2_MIN_WEIGHT)
    c_grid = np.where(measured, TL.read_field(a.d3_dir, TL.TAU).astype(np.float64) - tstart, np.nan)
    c = c_grid[dom]

    tau_c = PC.continued("tau", tstart, surf)
    ln = D4.line_profiles(tau_c, box.echoes, dom, box.vox, extra=[c_grid])
    n = len(ln.u)
    nvalid = ln.M.sum(1)
    run.count(DomainVoxels=N, D3MeasuredInDomain=int(np.isfinite(c).sum()), Nodes=n,
              NodesNotConverged=ln.not_converged, FeatureSDs=ln.sds,
              ValidNodesPerVoxel_p5_p50_p95=[int(v) for v in np.percentile(nvalid, [5, 50, 95])],
              VoxelsWithoutOwnNode=int((~ln.M[np.arange(N), np.clip(ln.j0, 0, n - 1)]).sum()))

    pairs, axis = D4.face_pairs(dom)
    P = len(pairs)
    ps = FG.pair_shifts(ln.F, ln.M, pairs, D4.LINE_STEP)
    x, y = pairs[:, 0], pairs[:, 1]
    rows = np.arange(P)
    jx = np.clip(ln.j0[x], 0, n - 1)
    s = ps.shift[rows, jx].astype(np.float64)
    w = ps.weight[rows, jx].astype(np.float64)
    gn = np.linalg.norm(ln.g[x], axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cosang = np.abs(ln.g[x][rows, axis]) / gn
    dcls = np.where(cosang <= 0.5, 0, np.where(cosang >= np.cos(np.radians(30.0)), 2, 1))
    d_vox = c[x] - c[y]
    dx_line = ln.extra[0][x, jx]
    dy_line = at_index(ln.extra[0], y, jx + s / D4.LINE_STEP)
    d_line = dx_line - dy_line
    use = w > 0
    run.count(Pairs=P, PairsWithWeight=int(use.sum()), EnergyRef=ps.energy_ref,
              PairsByDirection={DIRS[k]: int((dcls == k).sum()) for k in range(3)},
              ShareAtBound=round(float((np.abs(s[use]) >= SMAX - 1e-6).mean()), 4),
              AbsShift_p50_p95=[round(float(v), 4) for v in np.percentile(np.abs(s[use]), [50, 95])],
              Weight_p5_p50_p95=[round(float(v), 4) for v in np.percentile(w[use], [5, 50, 95])])

    lev = use & (dcls == 0)
    sign_stat = wstats(s[lev], d_vox[lev], w[lev])
    sign = 1.0 if (sign_stat.get("corr") or 0.0) >= 0 else -1.0
    run.count(SignFound=sign, SignFoundFrom=sign_stat)

    ux = ln.u0[x]
    table: dict[str, Any] = {}
    for lo, hi in (*BANDS, (0.0, np.inf)):
        bname = "all" if lo == 0.0 else f"{lo:g}-{hi:g}"
        table[bname] = {}
        for k, dname in (*enumerate(DIRS), (-1, "all")):
            m = use & (ux >= lo) & (ux < hi) & ((dcls == k) if k >= 0 else True)
            rv = wstats(s[m], d_vox[m], w[m])
            rl = wstats(s[m], d_line[m], w[m])
            table[bname][dname] = dict(
                pairs=int(m.sum()), n_vox=rv.get("n"), wsd_s=rv.get("wsd_raw"), wsd_d_vox=rv.get("wsd_d3"),
                corr_vox=rv.get("corr"), slope_vox=rv.get("slope_raw_on_d3"),
                n_line=rl.get("n"), wsd_d_line=rl.get("wsd_d3"), corr_line=rl.get("corr"),
                slope_line=rl.get("slope_raw_on_d3"),
                mean_w=round(float(w[m].mean()), 4) if m.any() else None)
    run.count(Table=table)

    # ---- the reading aid: least-squares δ from the level pairs
    A = sp.csr_matrix((np.concatenate([np.ones(lev.sum()), -np.ones(lev.sum())]),
                       (np.tile(np.arange(int(lev.sum())), 2), np.concatenate([x[lev], y[lev]]))),
                      shape=(int(lev.sum()), N))
    Wd = sp.diags(w[lev])
    lam_r = RIDGE * float(w[lev].mean())
    Mn = (A.T @ Wd @ A + lam_r * sp.identity(N)).tocsr()
    rhs = A.T @ (w[lev] * sign * s[lev])
    dinv = 1.0 / Mn.diagonal()
    its = [0]

    def cb(_: Any) -> None:
        its[0] += 1

    from scipy.sparse.linalg import LinearOperator

    sol, flag = cg(Mn, rhs, rtol=1e-8, maxiter=20000, M=LinearOperator(Mn.shape, matvec=lambda v: dinv * v), callback=cb)
    ncomp, _ = connected_components(sp.csr_matrix((np.ones(int(lev.sum())), (x[lev], y[lev])), shape=(N, N)),
                                    directed=False)
    run.count(LS=dict(Rows=int(lev.sum()), RidgeValue=lam_r, CGIterations=its[0], CGFlag=int(flag),
                      CGRelResidual=float(np.linalg.norm(Mn @ sol - rhs) / max(np.linalg.norm(rhs), 1e-300)),
                      ComponentsOfLevelPairs=int(ncomp), Delta_p5_p50_p95=[round(float(v), 4) for v in np.percentile(sol, [5, 50, 95])]))
    ls_grid = np.full(box.shape, np.nan)
    ls_grid[dom] = sol
    TL.write_field(a.out_dir, "ls_delta.nii.gz", ls_grid, box)

    # ---- flat maps
    gc = np.asarray(cols.raw["grid_col"], np.int64)
    gu, gv = np.asarray(cols.raw["grid_u"]), np.asarray(cols.raw["grid_v"])
    okc = gc >= 0
    maps: dict[str, dict[str, np.ndarray]] = {}
    map_rows: dict[str, Any] = {}
    for dp in MAP_DEPTHS:
        k = int(np.argmin(np.abs(cols.u - dp)))
        xyz = cols.xyz[:, k].astype(np.float64)
        has = np.isfinite(xyz).all(1)
        nn = np.clip(np.rint(np.nan_to_num(xyz)).astype(np.int64), 0, np.asarray(box.shape) - 1)
        lsv = np.where(has, ls_grid[tuple(nn.T)], np.nan)
        d3v = DL.trilinear(c_grid, xyz)

        def flat(v: np.ndarray) -> np.ndarray:
            o = np.full(gc.shape, np.nan)
            o[okc] = v[gc[okc]]
            return o

        m3, ml = flat(d3v), flat(lsv)
        both = np.isfinite(m3) & np.isfinite(ml)
        m3, ml = m3 - np.nanmean(m3[both]), ml - np.nanmean(ml[both])
        maps[f"{dp:g}"] = dict(d3=np.where(both, m3, np.nan), ls=np.where(both, ml, np.nan))
        r = wstats(ml[both], m3[both], np.ones(int(both.sum())))
        map_rows[f"{dp:g}"] = dict(cells=r.get("n"), corr=r.get("corr"), slope_ls_on_d3=r.get("slope_raw_on_d3"),
                                   sd_ls=r.get("wsd_raw"), sd_d3=r.get("wsd_d3"))
    run.count(Maps=map_rows)

    # ---- chains
    idx = -np.ones(box.shape, np.int64)
    idx[dom] = np.arange(N)
    pair_of = {a_: -np.ones(N, np.int64) for a_ in range(3)}  # the pair that starts at a voxel, per axis
    for a_ in range(3):
        m = axis == a_
        pair_of[a_][x[m]] = np.flatnonzero(m)
    okv = np.isfinite(c) & (np.abs(ln.u0 - CHAIN_DEPTH) <= CHAIN_BAND)
    cand: list[tuple[float, int, int]] = []
    for a_ in range(3):
        p0 = pair_of[a_]
        good_pair = np.zeros(N, bool)
        hasp = p0 >= 0
        good_pair[hasp] = (dcls[p0[hasp]] == 0) & okv[hasp] & okv[y[p0[hasp]]]
        cur = np.arange(N)
        run_ok = np.ones(N, bool)
        for _ in range(CHAIN_PAIRS):
            run_ok &= (cur >= 0)
            cc = np.where(cur >= 0, cur, 0)
            run_ok &= good_pair[cc]
            cur = np.where(run_ok, y[np.maximum(p0[cc], 0)], -1)
        for v0 in np.flatnonzero(run_ok):
            cand.append((abs(float(c[v0] - c[cur[v0]])), a_, int(v0)))
    cand.sort(reverse=True)
    uv_of = cols.uv[vcol]
    chains: list[dict[str, Any]] = []
    for score, a_, v0 in cand:
        vox_chain = [v0]
        for _ in range(CHAIN_PAIRS):
            vox_chain.append(int(y[pair_of[a_][vox_chain[-1]]]))
        vc = np.asarray(vox_chain)
        mid = uv_of[vc[len(vc) // 2]]
        if any(np.linalg.norm(mid - ch["mid_uv"]) < CHAIN_APART_MM for ch in chains):
            continue
        pch = pair_of[a_][vc[:-1]]
        u_c = float(ln.u[jx[pch[0]]])
        u_start = u_c
        lam0 = u_start - float(ln.extra[0][v0, jx[pch[0]]])
        cum, d3cum, wts = [0.0], [0.0], []
        for i, pi in enumerate(pch):
            q = np.array([u_c / D4.LINE_STEP])
            si = float(at_index(ps.shift, np.array([pi]), q)[0])
            wi = float(at_index(ps.weight, np.array([pi]), q)[0])
            wts.append(wi)
            u_c = u_c + si if np.isfinite(si) else float("nan")
            cum.append(u_c - u_start)
            d3cum.append(level_depth(ln.u, ln.extra[0][vc[i + 1]], lam0) - u_start)
        chains.append(dict(
            axis=a_, first_ijk=np.argwhere(dom)[v0].tolist(), mid_uv=mid, uv=uv_of[vc],
            u_first_last=[round(float(ln.u0[vc[0]]), 3), round(float(ln.u0[vc[-1]]), 3)],
            sum_carried=round(cum[-1], 4), sum_plain=round(float(s[pch].sum()), 4),
            d3_level_displacement=round(d3cum[-1], 4),
            d3_first_minus_last_voxels=round(float(c[vc[0]] - c[vc[-1]]), 4),
            weight_min=round(float(np.nanmin(wts)), 4), pairs_weight0=int(np.sum(np.asarray(wts) <= 0)),
            cum_carried=np.round(cum, 4), cum_d3=np.round(d3cum, 4)))
        if len(chains) == CHAIN_N:
            break
    run.count(ChainCandidates=len(cand), Chains=chains)

    # ---- check2.md
    L = ["# D4 step 1b: the second form's pair shifts against D3's one pass", "",
         f"Start {a.start_dir.name}, D3 {a.d3_dir.name}. Domain {N:,} voxels ({int(np.isfinite(c).sum()):,} with δ_D3 "
         f"measured); {P:,} face pairs, {int(use.sum()):,} with weight > 0; by direction "
         f"{run.rec['Counts']['PairsByDirection']}.",
         f"Sign found (level pairs, weighted): s ≈ {sign:+.0f} · (δ_D3(x) − δ_D3(y)); corr {sign_stat.get('corr')}.", "",
         "| band (u of x) | direction | pairs | SD s | SD Δδ voxels | corr voxels | slope voxels | SD Δδ lines | corr lines | "
         "slope lines | mean weight |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for bname, rec in table.items():
        for dname, r in rec.items():
            L.append(f"| {bname} | {dname} | {r['pairs']:,} | {r['wsd_s']} | {r['wsd_d_vox']} | {r['corr_vox']} | "
                     f"{r['slope_vox']} | {r['wsd_d_line']} | {r['corr_line']} | {r['slope_line']} | {r['mean_w']} |")
    L += ["", "Slopes are of s on the difference (weighted); SDs weighted.", "",
          f"Chains ({CHAIN_PAIRS} level pairs along one axis, u within {CHAIN_BAND} of {CHAIN_DEPTH}; "
          f"{len(cand):,} candidates):", "",
          "| chain | axis | u first/last | shifts summed, coordinate carried | plain sum | D3: level's depth, last − first | "
          "δ_D3(first) − δ_D3(last), voxels | min weight | pairs with weight 0 |", "|---|---|---|---|---|---|---|---|---|"]
    for i, ch in enumerate(chains):
        L.append(f"| {i + 1} | {ch['axis']} | {ch['u_first_last'][0]}/{ch['u_first_last'][1]} | {ch['sum_carried']} | "
                 f"{ch['sum_plain']} | {ch['d3_level_displacement']} | {ch['d3_first_minus_last_voxels']} | "
                 f"{ch['weight_min']} | {ch['pairs_weight0']} |")
    L += ["", "Flat maps (least-squares δ from the level pairs against δ_D3, each less its mean):", "",
          "| u | cells | corr | slope LS on D3 | SD LS | SD D3 |", "|---|---|---|---|---|---|"]
    for name, r in map_rows.items():
        L.append(f"| {name} | {r['cells']} | {r['corr']} | {r['slope_ls_on_d3']} | {r['sd_ls']} | {r['sd_d3']} |")
    (a.out_dir / "check2.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    # ---- figures
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ext = (float(gu[0]), float(gu[-1]), float(gv[0]), float(gv[-1]))
    fig, axs = plt.subplots(2, len(MAP_DEPTHS), figsize=(5 * len(MAP_DEPTHS), 10))
    for j, dp in enumerate(MAP_DEPTHS):
        for i, (key, lab) in enumerate((("d3", "δ_D3 (measured), mean removed"),
                                        ("ls", "least-squares δ from the level pairs, mean removed"))):
            im = axs[i, j].imshow(maps[f"{dp:g}"][key].T, origin="lower", cmap="RdBu_r", vmin=-MAP_RANGE,
                                  vmax=MAP_RANGE, extent=ext)
            axs[i, j].set_title(f"{lab}, u = {dp}", fontsize=9)
            fig.colorbar(im, ax=axs[i, j], shrink=0.8)
    fig.suptitle(f"D4 step 1b on {a.start_dir.name}: second form, reading aid; colour range ± {MAP_RANGE}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(a.out_dir / "check2-maps.png", dpi=70)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(13, 6))
    k28 = f"{CHAIN_DEPTH:g}"
    if k28 in maps:
        im = axs[0].imshow(maps[k28]["d3"].T, origin="lower", cmap="RdBu_r", vmin=-MAP_RANGE, vmax=MAP_RANGE, extent=ext)
        fig.colorbar(im, ax=axs[0], shrink=0.8)
    for i, ch in enumerate(chains):
        axs[0].plot(ch["uv"][:, 0], ch["uv"][:, 1], "-", lw=2, color=f"C{i}")
        axs[0].plot(*ch["uv"][0], "o", color=f"C{i}", ms=5)
        mm_ = np.arange(CHAIN_PAIRS + 1) * float(box.vox[ch["axis"]])
        axs[1].plot(mm_, ch["cum_carried"], "-", color=f"C{i}", label=f"chain {i + 1}: shifts summed")
        axs[1].plot(mm_, ch["cum_d3"], ":", color=f"C{i}", label=f"chain {i + 1}: D3, the level's depth")
    axs[0].set_title(f"δ_D3 at u = {CHAIN_DEPTH} (mean removed) with the chains (dot = first voxel)", fontsize=9)
    axs[1].set_xlabel("along the chain (mm)")
    axs[1].set_ylabel("depth of the first voxel's content, less its depth at the start")
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(a.out_dir / "check2-chains.png", dpi=70)
    plt.close(fig)
    run.done()


if __name__ == "__main__":
    main()
