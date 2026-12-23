# One patch, from the outside in: the outer surface, then τ

State: items 1 to 5 are merged. Item 4's results (D3) are in
`reports/Column fit on one patch.md`, and item 5's (D4, run from D0) in
`reports/Tau as a field on the patch.md`. Item 6 (the second patch) is
run and merged; its tables are in the item's `results.md` and not yet in
a report. Item 7 (D5, whole profiles matched over a range of distances,
and the measures per voxel) is specified and not started.

## Goal

Find out, in one small patch of cortex, whether the laminar analysis is
feasible, without first solving the geometry of the whole hemisphere.

The order of the work is turned round. Until now the top surface Σ was
grown outward from the white surface, and τ was solved together with it.
In this plan:

1. the outer surface of the cortex comes first, from the cortex label and
   the image;
2. τ is grown inward from that surface, in the patch only.

The plan names the algorithms to implement for both steps, and how to
compare them. It does not pick a winner: the comparison does that.

What this plan does not do: fused sulci, the topology of Σ on the
hemisphere, contacts, excisions, and scale. The patch in hand has no fused
sulcus, and the work starts on that patch only. That work continues on its own
track. This plan gives it two things: a target to measure against, and
evidence about which terms of the τ model the laminar signal needs.

## The patch

- Centre: voxel (606, 214, 596) of the right hemisphere (the user's
  choice). Labels: the three-echo excised dseg as it is, with no label
  edits.
- The patch is the "near" ribbon: the cortex that is connected to the
  centre through the cortex label within 5 mm. The path does not cross the
  WM, so the cortex of the next gyrus is not in the patch.
- Everything is computed in 3D in a box with a margin round the patch, and
  only the patch is judged. The first margin is 8 mm. Results within 2 mm
  of a box face are not used (the main plan's rule for boxes). The margin
  is tested: the same run in a larger box must give the same result in the
  patch. The grid ends 93 voxels (14.9 mm) beyond the centre on the +i
  side, so the larger box cannot grow there; the test is of the other five
  faces.

### The second patch

- Centre: voxel (668, 219, 539) of the right hemisphere (the user's
  choice), with the same labels and the same rule for the patch and its
  box. Where the grid ends inside the margin, the box ends there, and the
  record says which faces.
- Its purpose is a test without tuning. On the first patch, echo 3 was
  read while ε and μ were chosen, so its score there is not independent.
  On the second patch every setting is the first patch's, fixed before
  the run, and echo 3 is a fair test.
- The outer face of this patch is slightly abraded in places (the user's
  remark). There the surface that step 1 finds is the cut face of the
  tissue, and the upper layers are missing, so depth 0 is not the top of
  the cortex. No rule is added for this: the candidates run as they are,
  and the views show what they do there. The measures are given for all
  the columns; if the user outlines the abraded part, they are also given
  inside and outside the outline.

## What the first look showed

Scratch scripts, whole right hemisphere and this patch (2026-12-17).
These numbers are with the user's label edits of that day applied; work
item 1 gives the patch's numbers again without them:

- Thickness from the outside, T = distance to the outside + distance to
  the WM labels, has a median of 2.6 mm over the cortex label. 7.9 cm³ of
  179.7 cm³ has T above 4 mm. Thick cortex is a small share.
- In the patch there is no fused sulcus (no ridge of the WM distance
  inside the cortex label) and no label other than cortex, WM and outside.
  A fused sulcus lies just outside the patch, inside the box. Nothing is
  judged there.
- Relative depth by distance already orders the echoes tightly. All three
  echoes fall with depth, most in echo 3. Echoes 2 and 3 have a shallow
  minimum near 0.6–0.7 of the depth (a few percent). The pooled profile
  mixed two ribbons, so this is not yet a band.

## What the earlier work says about these two problems

Sources: `docs/version-2-plan.md`; the reports in `reports/`; the draft
plans `docs/plans/top-surface.md` (PR #222) and `docs/plans/tau-mesh.md`
(PR #231); the reports "Global sparse tau solve" (PR #221) and "Tube
front-growth solver" (PR #218); `docs/plans/column-solver.md`,
`flow-field-phantoms.md` and `bent-columns-trial.md`.

### The outer surface

- **The label's outer face is a biased start, not the answer.** The cortex
  label runs 1–3 voxels into the medium round most sulci and fills thin
  channels. The medium is at the noise floor (45 in every echo, against
  514 for cortex in echo 2). Echo 1 has the largest contrast between
  tissue and medium and the lowest noise. So the image's own edge is
  strong where the outside exists.
- **A surface that is one level of one field cannot cross itself.** The
  pial surface as a height over columns tangled (257k–337k crossing
  triangles); the contoured base did not. Marching tetrahedra on one field
  (`baillarger.mesh`) gives this guarantee.
- **A dark line alone is not a top.** Myelin bands and vessels are also
  thin and dark. The darkness horizon jumped to the far bank's stria where
  the contact line faded. A top needs a connection to labelled outside.
- **Smoothed labels fail in thin slots.** Label 0 smoothed by one voxel
  reaches only 0.72 in a 0.16 mm slot. The antialiased field of label 0
  (`antialias.thin_plate`) keeps every voxel's sign and took 5.9 s on a
  box.
- **Σ grown outward from the white surface was hard for reasons that a
  given outer face removes.** The stop energy jumps when a voxel changes
  side; each vertex sees only a few voxels, so Σ came out rough; the
  no-crossing, gap and fold rules refuse many moves. Those rules exist
  because the surface was a moving mesh with no outer face given.
- **Zero thickness is valid** at an excision. There is none in this patch.

### τ

- **The model** (user, 2026-11-12 to 11-18): τ = 0 on the top; no named
  bottom; where there is contrast, the contrast decides; elsewhere equal
  volume and tangential smoothness on every level set; a weak pull that
  makes |∇τ| about 1 per mm. τ is negative in tissue; this plan writes
  depth = −τ.
- **τ = 0 on an explicit surface removes the ridge problem.** On the voxel
  grid a ridge of τ in tissue has ∇τ = 0, where the equal-volume term is
  not defined; the global solve froze there.
- **What stays hard in a clean patch:**
  - the scale bias: the quadratic ("scaled") terms get smaller when τ is
    flatter, so they reward a flat τ. Only the pull holds the scale;
  - stencils at a curved boundary: the central-difference stencil has a
    checkerboard null mode, and the first ghost stencil left cells
    uncoupled. The three-point (Shortley–Weller) derivative repaired it;
  - the lagged quadratic solve is not a descent step: on site 1 it went
    into a two-cycle (0.295 mm);
  - no estimator of equal volume is validated. The closed form from
    curvature and the 1-ring area both failed; on open V1 the stria's
    depth fraction by distance moves with curvature (ρ +0.63), and both
    equal-volume estimators over-correct (ρ −0.67, −0.69);
  - a least-squares fitted T under-reads long columns (2.81 mm against
    3.29 mm of path);
  - the open border of the crop.
- **What the hemisphere needed and a patch with a given top does not:**
  ownership, banks, the face test, copies of unknowns at contacts,
  remeshing of a moving Σ (fTetWild, Omega_h, prism shells), tubes.
- **Rules that bind this plan:** always 3D; real patches, not phantoms,
  for the τ solver; diagnostic views, not pass criteria; a scan of a
  setting is a finding, not tuning; no bank rule; no GPL; heavy runs under
  `scripts/memguard`; the smallest band to search for is 2–3 voxels.

## Conventions and inputs

These hold for every script of this plan.

- **Grid.** Voxel indices (i, j, k) are those of the whole hemisphere,
  whose shape is (700, 384, 1148). The voxel size comes from the affine
  (0.16028, 0.16, 0.16028 mm); where this plan says h or "a voxel" for a
  length, it is 0.16 mm. Arrays of a run are on the box's grid, with the
  box's offset in the crop's sidecar (`crop/1`).
- **The boxes**, by `crop.voxel_box`, in voxels of the whole grid, the
  upper bound not included. The box: the centre ± 82 voxels (13 mm: 5 mm
  of patch and 8 mm of margin), 165 voxels per axis, 4.5 million voxels.
  The larger box: the centre ± 107 voxels (17 mm), but up to the grid's
  end (700) on the +i side; 201 × 215 × 215, 9.3 million voxels.
- **Labels.** Cortex 42; WM is `labels.FILLED_LABELS["R"]`; outside is 0.
  Tissue is every label but 0. A 6-connected piece of label 0 smaller
  than 64 voxels that does not touch a face of the box is tissue (a speck
  in the label, not the outside); the count is reported.
- **Distances to the label's face** (for "n voxels inside", "within n
  voxels") are from `antialias.signed_distance(tissue, clip)`, not from
  φ₀, which is not a distance inside its band.
- **A surface field** φ is float32, positive in tissue and negative
  outside; the surface is φ = 0. Meshes are in scanner mm. A surface file
  is written as the Σ steps are (`write_step` of
  `prototypes/scripts/sigma_steps.py`), so that the viewer's `--sigma-dir`
  reads it. Normals point into the tissue (along ∇φ).
- **τ** is in mm, 0 on the surface and negative in tissue; depth = −τ.
  A τ file is float32 on the box grid, NaN outside the domain.
- **Inputs** are paths that a script takes as arguments:
  - the labels: the three-echo excised dseg
    (`scratch/excisions-3echo/derivatives/…_desc-excised_dseg.nii.gz`);
    No label edits are applied, and no script reads an edits file. In
    this dseg the centre voxel is cortex, and the box holds only the
    labels 0, 41 and 42;
  - the echoes 1–3 (`~/data/baillarger/echoes/`);
  - the noise file
    `scratch/phase-1.2/derivatives/…_desc-orientnoise_noise.json`
    (`orient_noise.read_noise`), copied in work item 1. It was measured
    on these echoes (its echo 1 SHA-256 is the data home's). No new noise
    measurement is made.
- **Outputs** go to the directories that the script is given. The
  coordinator passes directories under `scratch/patch-outside-in/item-N/`;
    the inputs' copies are in `scratch/patch-outside-in/inputs/`. Each run
  writes `run.json`: its
  arguments, the settings and their values, the time, the peak memory and
  the counts that this plan asks for.
- **Settings.** Every number below is a first value. A scan of a setting
  (× 0.1 and × 10, or the stated pair) is a finding to report. No setting
  is changed to make a result look better.

## Step 1: the outer surface

All candidates give one surface field. `mesh.marching_tetrahedra` at
level 0 makes the mesh. So every candidate has no self-intersection by
construction, and no candidate moves mesh vertices.

### S0: the label's face (the baseline)

φ₀ = `antialias.thin_plate(tissue, dev)`.

- For: it exists; it is the start of every other candidate; the bias of
  the label becomes a number (the offset of the other candidates from it).
- Against: it carries the label's bias of 1–3 voxels and its filled
  channels.

### S1: the half level of the medium fraction

The medium has almost no signal, so near the surface a voxel's magnitude
is close to (1 − m) × the local tissue level, with m the medium's share
of the voxel.

- B_e, the medium's level in echo e: the median over the outside voxels
  more than 3 voxels from tissue.
- L_e(x), the local tissue level: the normalised Gaussian mean
  (σ = 0.64 mm, `orient`'s level scale) of echo e over the interior
  cortex, which is the cortex label more than 3 voxels inside the
  label's face. Where the Gaussian's weight is below 1e-3, L_e is the
  value at the nearest voxel where it is not.
- For one echo, m_e = (L_e − I_e) / (L_e − B_e). For the three echoes
  together, with a_e = L_e − B_e, r_e = L_e − I_e and C the noise
  covariance of the echoes' magnitudes (the noise file's thermal SDs and
  their correlation; not the covariance of the log echoes that `orient`
  forms from them): m = aᵀC⁻¹r / aᵀC⁻¹a. Two variants are run:
  echo 1 alone, and the three echoes. m is not clipped.
- The files are `m-echo1.nii.gz` and `m-echoes123.nii.gz`; each variant
  gives its own surface. S2 and S3 read the three-echo m.
- The band is the voxels within 4 voxels of the label's face. Outside the
  band the field keeps the label's sign.
- The outside is every 6-connected part of {band, m > 0.5} ∪ {outside
  beyond the band} that holds a voxel beyond the band. A band voxel with
  m > 0.5 that is not in it is tissue (a dark vessel or band inside the
  cortex). This is the user's rule against the stria trap.
- φ₁ = 0.5 − m in the band (|0.5 − m| at the voxels that the last rule
  makes tissue), and ± 0.5 with φ₀'s sign beyond it.
- Reported: the voxels at the band's edge where φ₁ and the label differ
  in sign (the band was too narrow there); the voxels that the connection
  rule made tissue; the label-0 voxels that became tissue and the tissue
  voxels that became outside; and the number of 6-connected pieces of the
  outside before and after. A slot one voxel wide can have m ≤ 0.5 in all
  its voxels, and S1 then closes it; these counts show that.
- For: a physical model; sub-voxel position from partial volume; local
  filters only, so the cost is linear and it runs in blocks and on the
  GPU.
- Against: dark vessels on the pia are connected to the outside and dent
  the surface (`orient`'s dark-outlier mask puts 73 % of the 0.32 mm rim
  in doubt); the superficial cortex is not at the mean tissue level, which
  shifts the half level; the Rician floor.

### S2: a smooth field with signs held only where the image is sure

`antialias.thin_plate` holds a sign at every voxel. S2 needs one addition
to it: an optional `unsigned` mask of voxels that have no sign
constraint. (The solver already calls its band "free" and has `held`, so
the new argument has another name.) This is a change to the package, in
its own PR with its tests: a field with `unsigned` empty is bit-identical
to today's; an unsigned voxel between two signed ones takes the
thin-plate value. The solver's stop test watches the voxels next to the
mask's boundary; with unsigned voxels it must also watch them and their
neighbours.

- The mask is S1's tissue (three echoes). The unsigned voxels are the
  band voxels with 0.1 < m < 0.9.
- There is no data term in the first version: between the sure voxels the
  surface is where the least bending puts it. A pull to m = 0.5 is added
  only if the user asks for it after the first views.
- For: it bridges vessel dents and noise with the same solver and the
  same band-only cost as the white surface (`docs/scaling.md`).
- Against: thin-plate smoothing can round a sharp sulcus bottom and close
  a slot narrower than its scale. The measure for this is the offset from
  S1 at slots.

### S3: two classes by the random walker

`skimage.segmentation.random_walker` (BSD; the solver of
`label_grow.grow`, with its scaling of the log echoes and its β) on the
band plus 2 voxels. Seeds in the band: tissue where m < 0.1, outside
where m > 0.9 and S1's connection rule holds. The 2 voxels beyond the
band are seeds with the label's class. Beyond them the field keeps the
label's sign. φ₃ = 0.5 − the probability of outside.
Two variants: echoes 2 and 3, as the brush; echoes 1, 2 and 3.

- For: the solver is in use and follows contrast between seeds; it gives
  a probability, which the segmentation must give in the end.
- Against: one sparse solve per band; its sub-voxel accuracy is not known;
  β is a setting.

### Not proposed, with the reason

- Σ grown from the white surface (T6 of the top-surface plan), and a mesh
  moved along its normals to the edge as FreeSurfer does: the vertex moves
  were rough and need the crossing rules. Held in reserve for the case
  that no field form places the surface well.
- A height over columns: it tangles.
- A darkness horizon or a Hessian sheet filter as the top: both failed on
  decoys (the far stria; vessels read as sheets).

### Views and measures for the surface

All measures are over the surface's patch: the geodesic disc of 5 mm on
the candidate's own mesh, round the vertex nearest the centre voxel's
closest surface point (`viewer.flatmap.geodesic_patch`). The share of the
patch's cortex voxels (work item 1) whose closest surface point is in the
disc is reported.

- The outlines of all candidates over echoes 1 and 2, in three planes
  through the centre and at ± 1.5 and ± 3 mm from it. Also one
  `*_step-NNN.surf.gii` per candidate in one directory, for the viewer's
  `--sigma-dir`.
- The edge profile: echoes 1 and 2 along each vertex's normal, from
  −1 mm (outside) to +1 mm in steps of 0.04 mm, trilinear. A vertex is
  used only if the echo-1 medium fraction m (S1) is above 0.5 at every
  step from 0.16 to 0.6 mm outside it (the share used is reported), so
  that the far bank of a narrow sulcus is not in the profile. The
  plateaus are the medians over −1 to −0.6 mm and over +0.6 to +1 mm.
    From the pooled median profile, scaled between its two plateaus: the
  offset of the half level from 0, and the 10–90 % width.
  From each vertex's own profile: the half level's offset, as a map and
  as its spread.
- The signed offset of each candidate from S0 (`surface_remesh.closest_on`
  to S0's mesh, signed by φ₀ at the vertex), as a map and as percentiles.
- Roughness: the angle between each vertex's normal and its neighbours'
  (median and 90th percentile; the white surface's 1.5°/3.7° is the
  reference). `mesh_checks.check_mesh` must report no crossing.
- Self-consistency: echo 1 against the three echoes; the box against the
  larger box (the surface offset in the patch).
- Where the candidates disagree by more than about a voxel: points on the
  pial edge that the user marks there, with each candidate's offset. The
  marking is the user's and the planning session's work, not the
  coordinator's; the coordinator gives the map of the disagreement.

## Step 2: τ

The domain Ω is the voxels inside the surface (φ > 0) whose distance to
the surface is at most 5 mm. τ = 0 on the surface. At the far edge of Ω
and at the box's faces nothing is imposed: an edge or a stencil that
leaves Ω there has no residual, and a derivative there is one-sided. The
WM label is not used by D0, D1 and D2.
Where a column enters the WM label is recorded as an event; its depth
there is a map to look at.

Each candidate is run on the chosen surface and on S0, so that the effect
of the surface on τ is also a result.

Checks of the code (not of the method): on a plane surface, straight and
oblique to the grid, D0 and D2a–c give depth = distance within 0.02 mm
away from the box faces; on a sphere D0 is exact within 0.02 mm. D1 at
ratio 1 is compared with distance on the same plane surfaces, and its
error is reported (the marcher's stencil has an error of its own). These
run with each candidate's script.

Next to the surface, a derivative of τ along an axis uses the surface
crossing as a point with τ = 0: the crossing is at the fraction θ of the
edge from the voxel to its outside neighbour (from φ, linear), and the
derivative is the three-point one through the crossing, the voxel and the
inner neighbour. With an outside neighbour on both sides, it is the
three-point one through the two crossings and the voxel. This is "the
three-point derivative" below.

### D0: distance from the outer surface

Depth is the distance from each voxel centre of Ω to the mesh
(`surface_remesh.closest_on`, which also gives the closest point). ĝ_D0
is the unit vector from the voxel centre to its closest point: the
direction in which τ rises. Columns are the straight lines to the
closest point. `closest_on` looks at the k nearest faces; the run
compares k = 24 with k = 96 on a sample and reports the largest
difference.

- For: it is the model with the pull alone; exact, linear cost, blocks and
  GPU; no setting. It is the start field for D1 and D2.
- Against: level sets are offsets of the surface. Behind a crown the
  offsets focus, and the distance has a shock within the cortex if the
  crown is tight. It is distance, not equal volume, so a band's depth
  should move with curvature.

### R1 and R2: two-surface depths, as references only

These name a bottom (the WM label's face), which the model does not. They
are the forms that other tools use, so they say how far a simple method
goes. Their depth axis is a fraction, 0 at the surface and 1 at the WM
face.

- R1: D0 / (D0 + d_wm), in the cortex label, with d_wm the Euclidean
  distance to the nearest WM voxel centre less half a voxel. The first
  look used it.
- R2: the Laplace potential u in the cortex label inside the surface,
  u = 0 on the surface (the crossing at θ) and u = 1 at the WM label's
  voxel faces, no flux through the box's faces; a 7-point Laplacian
  solved by CG. The earlier objections were that it needs the outer
  boundary first and that it makes fused cortex look open; step 1 gives
  the boundary, and the patch has no fused cortex. Still against: it
  thickens the outer laminae on crowns, the wrong way.

### D1: arrival time under the data's metric

One pass of anisotropic fast marching from the surface (`fronts.march`).

- The data normal n̂ and its coherence c come from `orient.orient_arrays`
  on the box, with the cortex mask dilated by 0.48 mm (as the column top
  stage), then `streamlines.eigen`. Two wider masks give the same
  candidates again, under a suffix: the cortex dilated by 1.2 mm ("-w12")
  and the tissue of Ω with no label in it ("-wO"), so that n̂ reaches past
  the grey-to-white edge (`patch_tau_lib.data_normal`, its dilation or
  mask; D1 and D2 take them as options). D2 uses the same n̂ and c.
- The metric is `riemann_from_direction(n̂, 1 + (r − 1) c)`, and the
  identity where `orient` gives no value. Two runs: r = 1 and r = 3 (the
  value of the earlier one pass).
- The sources are the voxels of Ω with a 6-neighbour outside the surface,
  as one front, each with its D0 as start time, so that the front leaves
  the surface itself and not the voxel centres next to it. `march` takes
  one start time per label today, and a front does not enter another
  label's voxels, so this needs one addition to `fronts.march`: an
  optional array of start times, one per seed voxel. The marching itself
  does not change. It is a change to the package, in its own PR with its
  tests (with no array, the result is bit-identical to today's).
- With it, D1 at r = 1 must reproduce D0 up to the stencil's error. That
  difference is reported as D1's own error.
- For: it exists; the contrast steers the columns; an arrival time has no
  interior extremum, so the level sets are ordered and the columns do not
  cross away from shocks.
- Against: the metric bends paths but does not put a lamina on one level;
  `orient` is in doubt in the outer 0.3 mm; the heap is sequential, so at
  scale it needs another solver of the same equation.

### D2: a least-squares field from the top

The unknowns are τ at the voxels of Ω. One solve minimises a sum of
squared residuals that are linear in τ, by CG on the normal equations
(tolerance 1e-8), as `streamlines.fitted_field` does from the WM side.
The residuals are kept as a sparse matrix A; if AᵀA needs too much
memory, it is applied as two products. The preconditioner is pyamg on the
pull's own normal matrix, which is a 7-point graph Laplacian.

A voxel of Ω closer to the surface than 0.05 voxel is not an unknown: its
τ is −D0. So no boundary edge is shorter than that.

ĝ₀ is the unit direction in which the field before rises: ĝ_D0 for the
first solve; after that the unit gradient of the last τ (central
differences; the three-point derivative next to the surface). At an
edge's midpoint it is the mean of its two ends, made unit again.

- **Pull**, on every 6-neighbour edge of Ω from voxel i to voxel j, with
  u the unit vector from i to j and h_u the voxel size along it:
  [(τ_j − τ_i)/h_u − ĝ₀·u] / (√2 σ_p). An edge from a voxel i to a
  neighbour outside the surface, with the crossing at θ:
  √θ [(0 − τ_i)/(θ h_u) − ĝ₀(i)·u] / (√2 σ_p). The edge form has no
  checkerboard mode.
- **Alignment**, at every voxel with a data normal:
  √(κ c) (I − n̂n̂ᵀ) ∇τ, with ∇τ by central differences, and by the
  three-point derivative next to the surface.
- **Smoothness** (D2b), at every voxel whose 3 × 3 × 3 stencil is in Ω:
  the 9 components of P H P / (√2 σ_t), with H the Hessian of τ by
  second differences and P = I − ĝ₀ĝ₀ᵀ.
- **Equal volume** (D2c), at the same voxels: √w_eq (tr H − 2 ĝ₀ᵀHĝ₀).
- First values, from `global_tau_energy.py` on the branch
  `claude/tau-shell-cc08e1` (read it with `git show`): κ = 4,
  σ_p = log 2, σ_t = 1 mm⁻¹, w_eq = 0.569 / 2 mm² (that file divides by a
  patch area, which does not exist here; 1 mm² in its place is this
  plan's choice).
- The stages: D2a pull and alignment, started from D0; D2b + smoothness,
  started from D2a's result; D2c + equal volume, started from D2b's. Each
  stage is run for three solves (two lags). The run reports, per solve:
  the CG iterations, each term's share of the sum, the median and largest
  change of τ from the solve before, and the voxels left out of the
  second-order terms. The change is reported, not damped. τ is written
  after every solve (`tau_stage-<a|b|c>_solve-<n>.nii.gz`), so that the
  field's evolution can be shown.
- For the noise floor, D2c is also run with D1 (r = 3) in the place of D0
  as the start and the first ĝ₀.
- The grid check. D2c is run two times in a small box (the centre ± 56
  voxels, 9 mm): on the voxel grid, and on a grid of half the voxel size
  (224 voxels per axis), with φ, n̂ and c put on the fine grid by
  trilinear interpolation and the same weights. The difference of the two
  in the patch, against the noise floor, says whether the voxel grid
  limits the result. If it does, the cut B-spline lattice of the τ-mesh
  plan is the next representation.

The terms on patch thickness and on pairs of roots are left out: they
belong to the bottom, which is not named.

- For: every solve is convex and linear in cost; it is the "solvable cost
  first" form, with the surface faults of the earlier runs taken away, so
  it tests the energy and not the coupling to Σ.
- Against: the scale bias (measured as |∇τ| against 1 and as depth against
  path length); a lagged solve is not a descent step; soft modes where
  only the pull acts (deep in Ω).

### D3: alignment of the profiles in the unfolded volume

D3, D4 and D5 are the candidates that compare contrast between places. D0
uses no image. D1 and D2 use the image's local direction only: a level
is made parallel to the layering at each voxel, and nothing says that
the same band has the same τ at two places. D3 says that.

D3 is one pass. It keeps the columns of its start field and changes only
the depth along each of them. The corrected depths are then written back
as a field on the grid. D3 does not move the surface. The WM label enters
no term of it.

**Inputs**

- The start field: D0, and D2a-wO, which is D2a with the data normal on
  the tissue of Ω (no label in its mask). D0 has no image term, so D3 from
  D0 shows what the alignment does alone.
- The columns of the start field (`patch_columns.py`), with the trace
  end set for D3 by a rule that does not read the labels: each column
  goes to a coordinate of 4.4 (in mm for D0), or to the first decrease
  of its coordinate, or to the edge of Ω. The grey-to-white edge of the
  thickest cortex of the patch is at about 3.4 mm, so the range holds
  that edge and about 1 mm of WM for every column.
- A column's coordinate u is −τ of the start field along its path. The
  samples are at equal steps of u, 0.04, from u = 0 at the surface. A
  start with |τ_start| at most 0.008 mm counts as u = 0. A column whose
  start was moved inward by more has no sample at u = 0; its first
  samples are not valid.

**Features**

- The log of echoes 1 and 2 at the samples, each divided by its SD over
  all valid samples. Echo 3 is not a feature: it is kept to judge the
  result.
- The features are not averaged over neighbouring columns: the
  smoothness is on the warp, not on the data.
- No trend is removed and no sample is set to zero by a label. The
  shift estimator smooths at 0.16 and compares within a window of 0.32
  with the window's mean taken out, so a slow change of level does not
  act as a feature, and the grey-to-white edge keeps its full contrast.
- A sample is valid if the column reaches it and the three echoes are
  finite there.

**Pairs, shifts and weights**

- The pairs are the edges of the surface mesh between two columns of the
  patch's disc, each edge once, the vertex with the smaller index first.
- `flattening.pair_shifts` gives each pair's shift s_vw(u), with
  f_w(u + s) ≈ f_v(u), and its weight (the local correlation after the
  shift, if positive, times the saturation of the gradient energy; the
  reference energy is the median over the valid samples of all pairs,
  the module's rule). The estimator is `flatten.shifts` with its first
  values: derivative scale 0.16, window 0.32, shifts within ± 0.3.

**The warp**

- The fit finds, for each column v, its horizons z_v(λ) = λ + r_v(λ):
  the coordinate u at which column v has level λ. The levels are
  λ_j = 0.08 j up to the trace end.
- It is `patch_d3_lib.fit_smooth`: the loop, the data rows and the prior
  of `flatten.fit_warp`, with one more block of rows. With μ = 0 it gives
  `fit_warp`'s result exactly.
- Rows:
  - data: r_w − r_v = s_vw(λ + r_v) for every pair and level, with the
    pair's weight;
  - stiffness along the column: ε (r_v(λ + 0.08) − r_v(λ)) = 0, with
    ε = 0.2;
  - smoothness across the columns: √μ (r_v − the mean of r_w over v's
    mesh neighbours) = 0 at every level, with μ = 10, for each column
    with at least 3 neighbours. A warp that is linear across the surface
    costs nothing on a regular mesh, so the row does not pull the warp to
    zero or to a constant;
  - the anchor: r_v(0) = 0, which is the model's top anchor.
- Four outer iterations. The solver is CG with the line preconditioner
  (each column's own block). The preconditioner built from the prior
  (`precond="prior"`) is used only where the line solve does not
  converge. The minimiser is the same.
- The gauge. The pair rows fix only differences between columns, so the
  solution has the mean of r_v(λ) over the columns equal to 0 at each
  level: λ is the mean start coordinate of its horizon over the patch.
  This is the convention that sets D3's scale. A solve over another set
  of columns has another gauge, so D3's values are not compared between
  solves.
- Depth order. A horizon set keeps the order if z_v(λ) rises with λ, so
  if 1 + dr_v/dλ > 0. The fit does not enforce it. It is counted before
  anything is made monotone: the columns with a reversal, the levels
  where it happens, and the distribution of 1 + dr_v/dλ.

**Writing the result back as τ**

- On a column: the D3 level of a sample with start coordinate u is the λ
  with z_v(λ) = u (`flatten.tau_of`, which makes the horizons monotone
  first; the reversals are already counted). τ_D3 = −λ. A sample past
  the column's last level has no value.
- In the volume, δ = τ_D3 − τ_start at the samples becomes a field on Ω
  in three steps (`patch_d3_lib.writeback2`):
  - each sample's δ is spread to the 8 voxels round it with trilinear
    weights; the sums of the weighted δ and of the weights are kept as
    two volumes;
  - both volumes are smoothed by the same Gaussian, σ = 1 voxel, and
    divided. The result is δ where the smoothed weight is at least 1e-3;
  - δ on the other voxels of Ω is the harmonic fill: Laplace's equation
    with the measured voxels as fixed values and no flux at Ω's border.
- τ_D3 = τ_start + δ on all of Ω, so the field has the start field's whole
  domain, and columns traced in it do not stop where the samples end. The
  voxels are counted by source (measured, filled, not reached), and
  |δ written − δ at the sample| is reported by band of depth.
- The file is `tau.nii.gz` with its `run.json`, as every candidate's,
  under the names D3-D0-e0.2-w2 and D3-wO-e0.2-w2 (the start field, ε,
  the write-back). The columns and all measures of item 3 are run on it
  as on any candidate, so its rows stand beside the others. Those columns
  are traced in τ_D3, so they also show whether the field holds together
  away from the start field's columns.

**Reported for the field**

- |∇τ| (median, 5th and 95th percentiles), the folds, and the columns
  that are not monotone.
- The angle between ∇τ_D3 and the start field's gradient, by band of
  depth.
- The two starts are a test. The fields from D0 and from D2a-wO are
  compared by measures that do not depend on how a solve names its
  levels: the angle between their gradients, and the distance between
  their columns from the same vertex, by band of depth. Where the two
  differ, the result depends on the start and is not trusted.
- The bottom of the sulcus. The numbers are also given for the tenth of
  the disc's vertices with the strongest surface curvature of the sign
  that a sulcus bottom has (`frame.mesh_curvatures`, smoothed at 1 mm, as
  the band measure uses), beside the rest of the disc.

**The direction's checks**

None of these is a term of the fit. A pass keeps its columns, so the
direction of the columns is the start field's until the result is traced.
The model's columns are the gradient lines of τ, which cross τ's levels at
right angles. That they also cross the layers at right angles is an
assumption: at 0.16 mm the image shows the layers and not the radial fibre
bundles.

- The arrival at the grey-to-white edge: the angle between the column's
  tangent at its contrast edge and the normal of a plane fitted to the
  edge points of the columns within 1.0 mm in 3D. It says how far the
  columns are from crossing that edge at right angles. The neighbours are
  not taken by their distance on the flat map: where columns converge,
  the edge points of flat-map neighbours lie nearly on a line along the
  column, the plane then contains the column, and the angle goes to 90°.
  The normal of the plane is itself uncertain by several degrees, so
  smaller differences between fields are not read.
- The angle between the column's tangent and the data normal n̂ (c ≥
  0.3), by depth, as maps.
- The spreading of the columns: the area of each mesh triangle carried
  along its three columns to the coordinates 1, 2 and 3, over its area
  at the surface, against the surface's curvature. A bundle of columns
  from the tight side of a bend must spread with depth.
- Not done: penetrating vessels, the one marker in the image that the fit
  does not use. First only how many dark tubular structures in the patch
  run from the surface inward for more than 1 mm. If there are enough, the
  distance between each one's path and the column from the same surface
  point, by depth.
- Not done: marks by the user on vessels or other radial structures at
  the bottom of the sulcus, if the user makes them.
- The streaks of the en-face images at depth are compared with the
  columns' own convergence there (the flat position is the surface's, so
  converging columns smear the image); they are not read as anatomy
  unless that comparison leaves something over.

**Checks with a known answer, on the real columns**

- A known warp. Each column's features are resampled at u + r*_v(u),
  with r*_v(u) = a(p_v) u / u_max, where p_v is the column's position on
  the flat map and a is a smooth field of ± 0.3 over the patch (one
  period over the disc). The real profiles are not aligned to begin
  with, so the answer is known against the fit on the unwarped columns:
  the two fits must give the same horizons at the same samples of the
  image, up to one renaming of the levels that is common to all columns
  (the gauge). Reported: for each level of the unwarped fit, the spread
  over the columns of the warped fit's level at the same samples. No
  phantom is used.
- A second pass. D3 run again on the unfolded volume resampled at its own
  horizons gives a second r. The distribution of that r beside the first
  is reported. It says how much one pass leaves undone; it is not a step
  of D3.

**Measures that the fit does not own**

The fit makes neighbouring profiles of echoes 1 and 2 agree, so the
explained variance of those echoes rises by construction and proves
nothing. These do not have that fault:

- Echo 3, which is not a feature: explained variance by depth, over the
  cortex and to the contrast edge + 0.5 mm, beside the start field's.
- Columns left out. One run removes a random fifth of the columns from
  every pair. They keep their smoothness and stiffness rows, so their r
  comes from their neighbours by the fit itself. Explained variance of
  echo 3 on the left-out columns alone, against the same columns in the
  full fit and in the start field.
- Not done: a fit on echo 1 alone and a fit on echo 2 alone, whose
  difference would be D3's noise floor. Without it, D3 has no noise floor
  of its own.

**What is reported besides**

- The fit: per outer iteration the CG iterations and the weighted rms;
  the distribution of the shifts and the share at the ± 0.3 bound; the
  distribution of the weights; for each edge, s_vw + s_wv from a second
  call with the pair turned (it is 0 for an exact estimator).
- The horizons: maps of z_v(λ) on the flat map at the levels of the dark
  band and of the grey-to-white edge, and sections with the horizons
  drawn over echo 2 and echo 3 before the warp, and the same echoes
  after it.
- Where the thickness goes: 1 + dr_v/dλ by level (median, 5th and 95th
  percentiles over the columns) and as maps at four levels. It shows
  which depths are stretched or pressed to make the profiles agree.
- The coordinate at the contrast edge, at the label entry and at the
  dark band (spread), and the band against the edge (slope, rank
  correlation), as item 3 reports them.
- Time and peak memory. The patch is one solve.

**Limits**

- For: it applies the principle directly (contrast defines τ); every
  column starts at τ = 0 on a given surface, so the alignment of the
  tops, which was the hard part before, is given; columns with no data
  rows get from their neighbours nearly the result of the full fit.
- Against: the shifts have several minima; the order is not kept by the
  fit; a vessel or another feature that crosses the layers is aligned
  like a layer; one stiffness along the column both holds down the noise
  and charges for stretch, so moving the grey-to-white edge moves the
  dark band; a pass keeps its columns, and new columns traced in the
  result do not improve it (the report's rounds). It is judged only where
  the columns are judged good (columns before flattening).

### D4: τ as a field, with contrast compared between places

D4 has the term that D3 has and D1 and D2 do not: the same contrast has
the same τ at places near each other. Its unknown is the field on the
grid, not a depth along fixed columns. No column is part of the solve.
Columns are traced afterwards in the result, to judge it and to draw it.

**Where it stands.** As designed, D4 does not beat D3's one pass. The
best echo 3 that it reaches over all columns is that of one solve at
loose weights: 0.926 explained by depth against D3's 0.928. The spread
at the contrast edge stays about twice D3's (0.30 against 0.15), ∇τ is
15° to 18° from the measured layer normal (D3: 7°), and many columns
merge or are not monotone. More iterations lower echo 3 at every weight
that moves the field far from its start. The report is `reports/Tau as a
field on the patch.md`. This is a result for this estimator and this
iteration, not for a field as the unknown.

Why a field. In D3 the fit along the columns was sound and its
correction was a smooth function of position; what failed was each step
between columns and field. A field has no such step.

**Inputs**

- The surface S2c and the patch, as for D3. Ω as for D2.
- The start field τ_start: D0 or D2a-wO, each its own run. D3's result
  is not a start, so that D4 is judged alone. The runs so far are from
  D0.
- Features: the log of echoes 1 and 2, each divided by its SD, as in D3.
  Echo 3 is not a feature.
- No label enters a term. The solve's domain is the same for both
  starts: the tissue voxels of Ω within 2 voxels (0.32 mm) of a sample
  of D0's columns from the patch's disc, those columns traced with D3's
  label-free end (to 4.4 mm). It is the patch's cortex and about 1 mm of
  the white matter below it, 149,271 voxels. At the domain's sides and
  bottom nothing is fixed (zero flux).

**The unknown**

- Δ = τ − τ_start on the voxels of the domain; Δ = 0 on the voxels that
  the surface cuts. One iteration's increment is δ. Outside the domain
  the field is τ_start plus a harmonic continuation of Δ through Ω.

**The data term: shifts between neighbours**

- Each voxel has a short profile of the features along the current
  field's gradient line through it, 0.8 to each side in τ, on nodes
  every 0.04.
- For two face neighbours x and y, D3's shift estimator
  (`flattening.pair_shifts`, as it is) gives the shift s_xy between
  their profiles and its weight, at the node nearest x's own depth. The
  shift is bounded at 0.3.
- The row, on the increment: δ(x) − δ(y) = −s_xy.
- Pairs whose axis is within 30° of ∇τ have no row: both voxels are on
  nearly one line, so their shift is near 0 by construction and the row
  would only be a stiffness along ∇τ.

**Regularity, on Δ**

- It acts on the whole change from the start field, not on one
  iteration's increment. On the increment, each iteration forgets the
  last one's regularity and the coordinate drifts.
- Smoothness along the levels: the second differences in two directions
  perpendicular to the current ∇τ, weight μ_t.
- Smoothness across the levels: the second difference along ∇τ, weight
  μ_n.
- A weak pull of |∇τ| to the start field's: the first difference along
  ∇τ, weight ν.
- No folds is checked, not enforced.

**The gauge**

- The data rows see only differences between places, in units of τ.
  Compression of all the levels lowers every shift and aligns nothing,
  and a weak ν does not stop it.
- So each solve has one more row per level of the current field (bins of
  0.08 in τ, linear weights): the mean of Δ over the level's voxels is
  0. The mean is over voxels, so a level is weighted by its volume at
  that depth. The gauge holds a level's mean, not the scale at a place.

**The solve**

- Lagged: the profiles, shifts and directions from the current field;
  one sparse least-squares solve (CG); the field is updated; repeat.
  Every iteration is reported, to the end of the run.
- The patch only. One solve has one unknown per voxel of the domain and
  takes about two minutes.
- No weight is chosen. The runs cover (μ_t, μ_n, ν) from (10, 1, 1) to
  (0.01, 0.001, 0.001).

**Checks**

- Settling, per iteration: the size of the step, the folds, |∇τ| (5th,
  50th and 95th percentiles), the levels' scale, and echo 3's explained
  variance on columns traced in that iteration's field. A field that
  grows rougher with the iterations, or whose echo 3 falls, has failed.
  At (10, 1, 1) the iteration settles and stays near D0. At (1, 0.1,
  0.1), run to eight iterations, it fails.
- Not run, since no setting that moves the field passes the settling
  check: the identity check (one more iteration of a settled field
  changes nothing), the runs from D2a-wO, and the run with a fifth of
  the domain's voxels, in blocks of 1 mm on the flat map, given no data
  rows.

**Measures the solve does not own**

- Item 3's columns and measures on the result, beside D0, D2a-wO and
  D3's one pass: the spread of the coordinate at the contrast edge and
  at the dark band (the band also as a share of the thickness), band
  against edge, echoes 1 and 3 explained by depth, the angle of ∇τ to
  n̂, folds, columns that are not monotone.
- The same for the tenth of the vertices at the bottom of the sulcus,
  with the arrival angle at the contrast edge and the spreading of the
  columns, as "The direction's checks" defines them.
- The laminar images in the form the user reads, by `patch_laminar.py`.
  The same depths and the same grey rule as for D0 and D3 (each en-face
  image by its own percentiles, each candidate's sections by that
  candidate's percentiles); the six-panel section figure has one grey
  range for all its panels.

**Limits**

- For: one unknown and no step between two representations; the
  regularity acts where it is meant; the cost on the patch is small.
- Against: noise in the shifts goes straight into the direction of ∇τ,
  and columns merge where the field compresses. Where columns merge,
  explained variance and spread count the same voxels many times, so
  they flatter the field.
- Open: why the iteration fails at the looser weights. Units of τ in the
  data rows are not the cause, or not the only one: with the rows in mm
  the local compression goes on. Whether a band belongs at a constant
  depth or at a constant share of the thickness is not answered by the
  solve.

### D5: whole profiles matched over a range of distances

D5 is D3 with three changes, each taken from a published method for the
same problem in layered rock, so that the comparison of contrast between
places is not designed again here. The method is the simultaneous
correlation of many well logs (Wheeler and Hale, 2014): every trace's
whole profile is matched to many others' by a monotone stretch, and one
least-squares system makes the matches agree. Nothing names a band, and
nothing is seeded, so several bands in one place all count. The sources
are the method's thesis (Wheeler, 2015), read in full, and the authors'
source code with its comments; the 2014 abstract was not found. The
code's licence is the Common Public License 1.0: it is read, and nothing
is copied from it.

D5 takes two things from the literature. The simultaneous solve is the
thesis's: the matches are measured once, one least-squares system makes
them agree, the mean of the correction over the traces is 0 at each
level, the ends are free, nothing is anchored, and five passes update
only where the matches are read. The match of one pair is the dynamic
warping of Hale (2013): the squared difference under a hard limit on
the strain. Where D5 differs from the thesis, it keeps D3's form or
Hale's, and the difference is deliberate:

| | the thesis | D5 |
|---|---|---|
| matched signal | the raw log values | the derivative of the smoothed features (D3's) |
| cost of a match | \|Δf\|^(1/8) | the squared difference (Hale) |
| strain along the trace | no limit | at most 0.25 (Hale) |
| missing samples | filled with random values of the same log | a neutral cost, and no data row |
| weights | one per pair, from its total error | one per sample (D3's) |
| pairs | all pairs | the neighbours and a few per distance |
| smoothing along the trace | in the preconditioner | the stiffness rows, ε (D3's) |
| a constant shift per trace | solved first | not a separate step |
| several signals | one match per log type | one joint match of the two echoes |

All pairs is not possible with this many traces. The two echoes are the
same tissue on the same trace, so they have one shift; the single-echo
fits are the separate matches. No row of this table is a setting to
scan.

What stays from D3: the unknown (each trace's horizons z_v(λ) = λ +
r_v(λ)), the features (the log of echoes 1 and 2, each divided by its
SD; echo 3 is kept to judge), the data row's form, the stiffness along
the trace (ε = 0.2), the gauge (the mean of r_v(λ) over the traces is 0
at each level), the write-back (`patch_d3_lib.writeback2`), and the two
start fields (D0 and D2a-wO). No setting is swept.

**Change 1: whole profiles, with free ends.** D3 reads a shift of at
most 0.3 in a window of 0.32. D5 matches the whole trace.

- The matched signal: the derivative along u of each feature smoothed at
  0.16 (D3's scale), both echoes. A slow change of level between two
  places does not act, and every band edge and the grey-to-white step do.
- The match of a pair (v, w) is dynamic warping: the monotone map
  u ↦ u + s_vw(u) that makes the two signals differ least, with |s| at
  most 0.8, a strain |ds/du| of at most 0.25, and free ends: the map
  may begin and end at any lag within the limit, so the tops of two
  traces need not correspond. The cost is the squared difference,
  summed over the two echoes' signals: one match per pair. The errors
  are not smoothed.
- A sample that is missing in either trace has a neutral cost (the mean
  of the valid lags' costs at that sample), so it sets no preference;
  it has weight 0 and gives no data row. The share of each pair's path
  over missing samples is reported.
- The top is not an anchor. The row r_v(0) = 0 of D3 is not used. A trace
  that starts on an abraded face then takes the levels that its bands
  give it. τ at the outer surface is reported as a map; on an intact
  surface it is near one value, and where the upper layers are gone it
  is deeper.
- Without the anchor a trace's top can take a level below 0, so the
  levels run from −0.8 to 5.2. Reported per level: the traces with a
  data row there, and the traces that the gauge's mean is taken over.
  τ_D5 may then be positive in tissue next to the surface; it is not
  shifted or clipped, and those voxels are counted and shown on the
  map.
- The write-back's δ is not 0 at the surface, as D3's was. For columns
  traced in a D5 field, τ is continued outside the surface as the
  distance plus δ at the nearest tissue voxel, so that the continuation
  has no jump. The other candidates' continuation does not change.
- Weights are per sample, as in D3, read after the match: the local
  correlation of the two matched signals in a window of 0.32, if
  positive, times the saturation of the gradient energy. A band that is
  in one trace and not in the other gets a low weight there and does not
  spoil the rest of the pair.

**Change 2: pairs over a range of distances.** D3 pairs only the mesh
neighbours. D5 pairs each trace with its neighbours and with traces
farther away, because a match over a long distance does not add up the
errors of many short ones.

- For each trace: its neighbours (D3's rule), and two traces drawn at
  random, with a fixed seed, at each of the distances 0.5, 1, 2 and 4 mm
  (within a quarter of the distance), measured in 3D between the traces'
  starts. A pair is used once.
- A pair may join the two sides of a crown through the WM blade. That is
  the same cortex seen twice, and the match does not use the geometry.

**Change 3: the matches are measured once, and the solve is on the
whole field.** The matches come from the traces as sampled once in the
start field. Nothing is sampled again from a fitted field and matched
again: that was the rounds, which made D3 worse.

- The data row is D3's, r_w − r_v = s_vw(λ + r_v), with s the match's
  whole offset. Five outer passes update only where s is read, as the
  published code does; after each pass z_v(λ) is made to rise with λ,
  and the reversals are counted before that.
- The smoothness across the traces (D3's μ) is not in the published
  method, whose long pairs do that work. Two fits per start: μ = 0, the
  published form, and μ = 10, D3's.

**The traces.** They are gradient lines of the start field, as D3's
columns, but started at the level u = 1.5 of the start field, one at
each voxel of the patch's tissue that the level passes through, and
traced both ways: outward to the surface or the edge of Ω, and inward to
u = 4.4, the first decrease of u, or the edge of Ω. Started there, they
spread toward the surface under a crown and run together over a shorter
length below it than columns from the surface do. The area that a bundle
keeps at each depth is reported.

**Checks**, all on the real patches:

- Identity: a pair of a trace with itself gives s = 0, and a fit of a
  trace set against itself gives r = 0.
- A known warp, as D3's check: half of the traces' features are
  resampled with a known smooth r*, with tops moved, and the fit gives
  it back.
- Loop closure, the check against matching the wrong band: for sets of
  three traces whose three pairs are all in the fit, the offset round
  the loop, by the pairs' distances and by depth. It is reported as a
  distribution and a map, and it gates nothing.
- The noise floor: the fit with echo 1 alone against echo 2 alone.
- The fixed point. A right τ is its own unfolding: traces sampled in
  τ_D5 and matched again must give offsets near 0. This is measured once,
  as a measure, and is not fitted again.
- The two starts, as for D3.

**Reported**: the measures per voxel (below) and item 3's measures, on
both patches, beside D0, D2a-wO and D3's one pass; the checks; τ at the
outer surface; the reversals; the folds; the laminar images and the six
sections for the user.

### Not proposed, with the reason

- Tube front growth: 10–13 hours for 1 cm³.
- P2 tetrahedra, cut B-splines, prism shells, Omega_h: they hold τ behind
  a Σ that moves. Here the surface is fixed for the first comparison. If
  D2's grid check shows that the voxel grid limits the result, the cut
  B-spline lattice of the τ-mesh plan is the next representation.
- Moving the surface by the τ energy: a later stage, after τ on a fixed
  surface is understood.
- The joint warp by QPBO: it solves the top and the levels together; here
  the top is given.
- Tracking one named layer from a seed, and finding the image's
  gradients and linking them into surfaces: the cortex has several
  contrast bands in many places, bands begin and end, and a tracker does
  not know which band it is on. Published methods match whole profiles
  and need neither (D5).

### Columns and the unfolded volume

- The tracer is new code (`streamlines.descend` stops at the first WM
  sample and near box faces, so it is not used). A column starts at each
  vertex of the surface's patch (the 5 mm disc) and follows −∇τ (for R1
  and R2, the gradient of the fraction) into the tissue: second-order
  steps of 0.04 mm. The gradient is trilinear from the voxel gradients;
  for this only, τ is continued two voxels outside the surface as + the
  distance to it (and the fractions by their nearest value), so that the
  gradient exists at the surface. Where it still does not exist at the
  start vertex, the start moves along the vertex's inward normal in
  steps of 0.04 mm, at most one voxel diagonal; the move is recorded and
  the coordinate is not renamed. The column records its coordinate (τ or
  the fraction) at each step, and the step where it enters the WM label
  (the label of the nearest voxel).
- The trace goes 1.2 mm of path past the WM entry, so that the
  grey-to-white contrast is in every profile with a margin. Past the
  entry it stops at the first decrease of its coordinate or on leaving
  tissue; the edge of Ω stops it anywhere. The reach and the reason for
  the stop are recorded. The entry only says where the count starts; D3
  uses an end that does not read the labels. Columns whose coordinate
  decreases before the entry are counted as not monotone.
- Position on the surface: `viewer.flatmap.patch_flat_map` (LSCM) of that
  disc, with `distortion` reported. Its inputs (the edge graph of
  `mesh_graph`, the vertex-to-face table, vertices in mm) are as
  `viewer/flatmap.py` builds them.
- The unfolded volume: for each column, the three echoes at equal steps
  of its coordinate, found by interpolation along the path: steps of
  0.04 mm from 0 to 6 mm for D0, D1 and D2; steps of 1/60 from 0 to 1
  for R1 and R2. For views it is put on a 0.16 mm grid of the flat
  position.
- The thickness fraction of a column of D0, D1 or D2 is its depth over
  its depth at the WM event. With it, every candidate also has a
  coordinate from 0 to 1, and the measures below that say "as a fraction"
  use it (R1 and R2 use their own).
- "With the trend removed" means the log echo minus `orient`'s local
  level.

### Views and measures for τ

Each candidate's files carry a code letter; the key is a separate file,
so that the views can be shown with the candidates not named.

- Unfolded sections (the coordinate against position, along the two axes
  of the flat map through the centre) and maps at the fractions 0.2, 0.4,
  0.6 and 0.8, echoes 2 and 3 with the trend removed. For D0, D1 and D2
  also maps at depths of 0.5, 1.0, 1.5, 2.0 and 2.5 mm.
- How much of the image the coordinate explains: 1 − (mean variance
  within a bin) / (variance), per echo, over the patch's columns from the
  surface to the WM event, as a fraction in 40 bins. For D0, D1 and D2
  also in depth bins of 0.08 mm.
- Its guards: the share of the patch's voxels where ∇τ·ĝ_D0 < 0 (a fold;
  for R1 and R2 the gradient of the fraction, with the sign turned);
  columns that are not monotone; the acute angle between ∇τ and n̂ where
  c ≥ 0.7 (median and 90th percentile).
- The darkest band: each column's echo 3 profile with the trend removed,
  averaged over the columns within 0.5 mm on the flat map; its interior
  minimum within 0.6 mm of the pooled profile's interior minimum. Columns
  with no interior minimum there are counted, not forced. The window is
  in mm of path length. Reported, as a fraction for every candidate: the
  spread (IQR) of the minimum's coordinate, and its rank correlation with
  the surface's mean curvature (`frame.mesh_curvatures`) smoothed at
  1 mm. The sign of that correlation is the equal-volume test.
- Level shifts: the difference in the minimum's path length between
  columns less than 0.3 mm apart on the flat map; the share above 0.16
  and above 0.32 mm.
- For D0, D1 and D2 only. The scale: |∇τ| over the patch (median, 5th
  and 95th percentiles), and depth against path length along the
  columns. The depth at the WM event, as a map on the flat position.
- The noise floor: for D2c, the difference between the start from D0 and
  the start from D1; for D1, its difference from D0 at r = 1; for all,
  the box against the larger box. A difference
  between candidates below it is not a difference.
- Time, peak memory, and the cost at 50 µm for a whole brain by analysis
  (operations and memory per voxel, and what a block needs from its
  neighbours).

### Measures per voxel

On the second patch the columns from the outer surface run together
under the crown (a bundle keeps 2 to 6 % of its area at 3 mm), so every
measure that samples along them counts the same tissue many times.
These measures count each voxel once and use no column and no named
band.

The voxels are the tissue of Ω in the patch from
the surface to the contrast edge + 0.5 mm of the field under test, each
counted once.

- Explained variance by τ over the whole patch: as the measure above,
  with voxels in place of column samples, in bins of 0.08.
- The same within a ball: for ball centres on a 0.5 mm lattice in those
  voxels, 1 − (mean variance within a τ bin) / (variance) over the
  ball's voxels, for radii of 0.5, 1 and 2 mm. Reported per echo, raw and
  with the trend removed: the median over the centres, by the centre's
  depth, and as a map in the three planes. A field whose levels follow
  the layers nearby but drift over distance scores well at 0.5 mm and
  falls as the radius grows; a field that is rough scores badly at every
  radius.
- Run on D0, D2a-wO, the two D3 fields and D5's fields, on both patches.

## Work items

Scripts are in `prototypes/scripts/` and take their paths as arguments.
One file has one owner, so that sub-agents can work at the same time.

Branches. Each item is its own branch and PR, and no PR is merged by the
coordinator. A later item needs the earlier item's files, so its branch
is made by `start-task` (from `main`), then the earlier item's branch is
merged into it, and its PR's base is the earlier item's branch. The
branches stack as deep as the work needs, and no step waits for a review
or a merge: the coordinator goes on from its own branches. The user
reviews and merges the PRs in order when they choose; when an earlier PR
is merged, the next one is retargeted to `main`.

1. **The patch** (first, alone; the others read its outputs).
   - `patch_lib.py`: the conventions above as code: reading the crop and
     the run record, the labels, sampling, the
     three-point derivative, the plane and sphere fields of the code
     checks. Later items do not change it; an addition that a later item
     needs goes into that item's own lib file.
   - `patch_crop.py`: the copy of the noise file; the crop
     (`crop.write_crop`) of both boxes; the patch, as the cortex voxels
     that `fronts.march` (identity metric, the cortex label as the mask,
     the centre voxel as the seed) reaches within 5 mm.
   - `patch_first_look.py`: `scratch/outside-in/patch.py` on the crop,
     with this patch in the place of its ball. The whole-hemisphere
     script (`proto.py`) is not ported; its numbers stay as quoted above.
   - Done: the crop set, the patch mask and its volume, the three plane
     views with the patch outlined, and the first-look figures.
2. **The surfaces.** The coordinator first writes `patch_surface_lib.py`
   (the band, the specks, the surface writer, the surface's disc). Then,
   in parallel, one sub-agent each:
   - `patch_surface_s0.py` and `patch_surface_s1.py` (S1 reads S0's
     field);
   - `patch_surface_s3.py` (it reads S1's m: written against the file's
     format, run when S1 has run);
   - `patch_surface_measures.py` (written against the formats, run when
     the surfaces exist);
   - `antialias.thin_plate`'s `unsigned` mask with its tests: a branch of
     its own from `main` and its own PR, since it is a change to the
     package.
   - `patch_surface_s2.py`: a branch of its own, with item 2's branch and
     the `unsigned` branch merged into it; PR base item 2's branch.
   - Each surface run writes `field.nii.gz`, `surface_step-NNN.surf.gii`
     and `run.json`; `key.json` in the surfaces' directory maps the step
     numbers to the candidates.
   - Done: all candidates on both boxes, the measures and views, and the
     results file.
3. **τ.** The coordinator first writes `patch_tau_lib.py` (Ω, the
   three-point stencils as matrices, the continuation outside the
   surface, the τ file). Then, in parallel, one sub-agent each, on S0 as
   soon as item 2 has it; the runs are repeated on the chosen surface
   when the planning session names it:
   - `patch_tau_d0.py` (D0 and R1); `patch_tau_r2.py`; `patch_tau_d2.py`
     (with the grid check);
   - `fronts.march`'s start time per seed voxel with its tests: a branch
     of its own from `main` and its own PR, since it is a change to the
     package. Then `patch_tau_d1.py`: a branch of its own, with item 3's
     branch and that branch merged into it; PR base item 3's branch;
   - `patch_columns.py`: the tracer, the flat map, the unfolded volume
     (written against the τ file's format, run when the fields exist);
   - `patch_tau_measures.py` (written against the columns' format, run
     last).
   - Each τ run writes `tau.nii.gz` (R1 and R2: `fraction.nii.gz`) and
     `run.json`.
   - Done: all candidates on S0 and the chosen surface, both boxes, the
     measures and views, and the results file.
4. **D3**, after the results of item 3 are read, on one branch from
   `main` (items 1 to 3 are merged); PR base `main`.
   - `patch_columns.py`: the trace end as an argument (item 3's rule
     stays the default), for D3's label-free end.
   - `patch_d3_lib.py`: the columns' samples as the arrays that
     `flattening.pair_shifts` and the fit take, the pairs from the disc's
     mesh edges, the features, the fit with the smoothness rows, the level
     of a sample, and the write-back.
   - `patch_d3.py`: one run (start field, ε, μ, the columns left out) →
     the shifts' record, the horizons, `tau.nii.gz` and `run.json`; with
     flags for the two checks. `patch_d3_write2.py`: the write-back of a
     run's horizons.
   - The fit's own tables and figures: `patch_d3_smooth_report.py` (μ),
     `patch_d3_eps_report.py` (ε), `patch_d3_band_echo.py` (the dark band
     by echo), `patch_d3_guard.py` (the angle to the start field),
     `patch_d3_sections6.py` (sections side by side). The measures of item
     3 are run on D3's fields by item 3's scripts.
   - `patch_d3_rounds.py`: the comparison of rounds, and the direction's
     checks. Its arrival angle uses the plane on the flat map, not the 3D
     plane that this plan defines; the 3D angles in the report are from a
     separate analysis that is not tracked.
   - `baillarger.flatten` and `baillarger.flattening` are used as they
     are. A change to either is a question to the planning session.
   - Done: D3 from D0 and from D2a-wO on S2c, box, with item 3's measures
     beside the start fields, the sweeps of μ and ε, the rounds as a
     tested variant, and the report.
5. **D4**, on one branch on item 4's branch as its base; PR base `main`
   after item 4 is merged.
   - `patch_d4_lib.py`: the domain, the line profiles, the face pairs,
     the regularity's rows, the gauge, the lagged solve.
   - `patch_d4.py`: one run (start field, the weights, which pairs, the
     gauge, rows in τ or mm) → `tau.nii.gz` per iteration and
     `run.json`.
   - `patch_d4_measures.py`: every iteration beside D0, D2a-wO and D3's
     one pass: tables, curves, flat maps.
   - `patch_laminar.py`: the laminar images in the form the user reads.
   - `patch_d4_check.py` and `patch_d4_check2.py`: checks of a data term
     against D3's one-pass correction, with no solve. The first is of a
     data term that is not part of the design (the report has why).
   - Runs, on S2c, box, from D0: done, in `reports/Tau as a field on the
     patch.md`. Not run: the identity check, the runs from D2a-wO, the
     run with voxels left out.
6. **The second patch**, on one branch from `main`; PR base `main`.
   - No new method. The scripts of items 1 to 4 run on the second centre
     with the first patch's settings: the crop and the patch, S2c, D0,
     D2a-wO, and D3 as one pass (ε = 0.2, μ = 10, the second write-back)
     from each of the two starts. The margin test and the sweeps are not
     repeated. A script changes only where the first centre or a path is
     fixed in it, and the change makes it an argument.
   - No setting is changed in the light of this patch's results. A step
     that fails here is reported as a failure, with its views.
   - The measures are item 3's, on D0, D2a-wO and the two D3 fields, with
     the arrival angle from the plane in 3D. The script for that angle
     becomes tracked here.
   - The noise floor of D3, on both patches: the fit from D0 with echo 1
     alone and with echo 2 alone. The two corrections are compared
     (their difference on the flat map, its spread by depth, and the
     correlation of the two), beside the correction of the fit with both
     echoes. This says how much of a correction repeats between echoes.
   - Views for the user: the patch outlined in the three planes; S2c over
     echo 1; the laminar images and the six sections for D0, D2a-wO and
     D3; the flat maps of the depth of the contrast edge and of the dark
     band below the surface, on which a loss of the upper layers shows as
     both being shallow in the same place.
   - Results: `results.md` in the item's scratch directory, with the
     first patch's values beside the second's in every table.
7. **D5 and the measures per voxel**, on one branch from `main`; PR base
   `main`. Its own session, as item 5 had.
   - First: the thesis of the method is read. Its differences from D5
     are in the D5 section's table, and the results list them with the
     thesis's pages.
   - `patch_voxel_measures.py`: the measures per voxel, for a list of
     fields. Run first, on the fields that exist.
   - `patch_d5_lib.py`: the traces from a level, the warping of a pair,
     the pairs by distance, the weights, the fit (D3's loop with the
     changes of the D5 section), the loop closure.
   - `patch_d5.py`: one run (patch, start field, μ, which echoes) → the
     matches' record, the horizons, `tau.nii.gz` and `run.json`.
     `patch_d5_checks.py`: the checks.
   - `baillarger.flatten` and `baillarger.flattening` are used as they
     are; D5's changes are in the prototype. Dynamic warping is written
     here from the published description; no dependency is added.
   - Runs: the checks; then both patches, from D0 and from D2a-wO, with
     μ = 0 and μ = 10: eight fits, and the two single-echo fits per
     patch from D0 at μ = 0. No sweep, no round.
   - Views for the user, sent as each exists: the per-voxel maps of the
     fields that exist; for each D5 fit the laminar images and the six
     sections beside D3's, and the map of τ at the outer surface; the
     loop closure's map.
   - Results: `results.md` in the item's scratch directory, both patches
     side by side.
8. What goes into the package, with format specs (BIDS names, sidecars),
   is decided from the results of items 4 to 7.

## How the work is run

A coordinator session implements work items 1 to 3, with sub-agents for
the parallel parts. Item 4 starts when the user says so, under the same
rules. The session that wrote this plan (the planning
session) answers its questions and reads its results. The user sees the
results through the planning session, and gives decisions through it.

- **The coordinator** follows the project's workflow (`CLAUDE.md`, the
  `start-task`, `parallel-agents` and `ship` skills): one worktree and
  branch per item, one dependency sync before sub-agents start,
  sub-agents with no git writes, every sub-agent diff read before the
  checks, PRs opened without waiting, no merge. Prototype scripts need no
  tests of their own beyond the code checks of this plan; the package
  change does.
- **Results, not conclusions.** For each item the coordinator writes
  `results.md` in the item's scratch directory: what was run, the tables
  of the measures, the list of figures, every deviation from this plan,
  every failure, and every assumption it made. It does not rank the
  candidates, change a setting to improve a result, or leave a failed run
  out. The planning session interprets the results and writes the report.
- **Questions go to the planning session**, not to the user: a message
  to the session that the start brief names (`SendMessage` with that
  session's id). A question gives the item, the file, what the plan says,
  what was found, and the choices. The coordinator goes on with the parts
  that the question does not block, and records an assumption that it
  works under meanwhile. It asks when:
  - the plan is unclear or two parts of it disagree;
  - a named function does not do what the plan says;
  - a code check fails, or a result looks wrong and the cause is not a
    bug that it can show;
  - a step needs a new dependency, a change to the package beyond the
    `unsigned` mask and the marcher's start times, a smaller domain,
    or a change to a format;
  - a run would need more than 16 GB or 30 minutes;
  - anything would read the user's label edits, write to
    `~/data/baillarger`, or start, stop or change a viewer that is
    running.
- **Progress goes to the user at each step, and nothing waits for the
  user.** The purpose is that the user can see the work going and step in
  if something looks wrong; it is a selection, not every output. At each
  of these points the coordinator sends the planning session a message
  with one figure, and goes on at once:
  - the patch: the plane views with the patch outlined;
  - each surface candidate when it exists: its outline over echo 1 in the
    three planes through the centre (and its surface file);
  - each τ candidate when it exists: its level lines (every 0.25 mm) over
    echo 2 in the same three planes, with the surface. For D2, one figure
    per stage with the three solves side by side, so that the evolution
    is seen;
  - each unfolded volume when it exists: the two sections through the
    centre;
  - each D3 fit when it exists: the same two sections of echo 3 before
    and after the warp, with the horizons drawn on the first.
  - D4: the flat maps of τ − τ_start beside D3's one pass; the
    per-iteration curves; the laminar images of the result.
  The planning session passes each on to the user in a few lines, with
  anything that looks wrong said first, and starts a viewer on the scratch
  outputs when a surface is worth a look in 3D. The full measures and
  figures come with the results at the end of an item. The user's remarks
  go back to the coordinator as messages from the planning session; a
  remark can stop or change a step.
- **Stops.** The end of a coordinator's turn sends its last message to
  the planning session. After item 1's PR and after item 2's results
  (with the path of `results.md`): a message, and go on. Item 3 runs on
  S0 as soon as it exists, and on the chosen surface when the planning
  session names it. After item 3's results: stop.
- Item 5 (D4) has its own session and its own branch, and reports to the
  planning session. Any further run of D4 waits for that session's word.
- Item 6 (the second patch) is the coordinator's, under the rules above.
  It sends the views of work item 6 as each exists, and stops after the
  results.
- Item 7 (D5) has its own session and its own branch, under the
  coordinator's rules, and reports to the planning session. It stops
  after the results.
- **Runs.** Heavy runs go under `scripts/memguard <whole GB>`, one at a
  time, with a cap of about 1.5 × the expected peak. The boxes are small
  (4.5 and 9.3 million voxels), so most runs are not heavy; two small
  runs may go at the same time.

## The user's decisions (2026-12-17)

1. The patch is the cortex connected to the centre within 5 mm of path
   through the cortex label.
2. R1 and R2 may name the WM label's face as a bottom, as references
   only. Neither becomes the model.
3. The surface candidates are compared by the edge profile and their
   offsets first. The user marks points on the pial edge only where the
   candidates disagree by more than about a voxel.
4. Fused sulci are out of the plan for now. The work starts on this patch
   only.
5. An Opus coordinator session with sub-agents implements the plan; the
   planning session answers its questions and interprets its results.
6. The labels are used with no label edits of the user's.
7. The branches stack, so that the work does not wait for the user's
   review of a PR.
8. The user sees the intermediate results as they come (the surfaces,
   the τ fields and how they evolve), and no step waits for the user's
   approval. The planning session names the surface that τ runs on and
   says why; if the user names another, the τ runs are repeated on it.
9. D1 starts at the surface itself (a start time per seed voxel in the
   marcher).
10. D2 has a grid check at half the voxel size.
11. The code is tracked prototypes on stacked PRs.
12. (2026-12-20) The sampling goes past the grey-to-white boundary, so
    that the boundary is a contrast feature of the profiles. τ is to
    keep that contrast level as it keeps the bands of the cortex. The WM
    label's face is not a term of any τ candidate but R1 and R2.
13. (2026-12-20) Item 4 is started, with D2a-wO (D2a with the data normal
    on the tissue of Ω) as the second start field.
14. (2026-12-20) The columns are the gradient lines of τ and may bend
    with depth where the thickness changes, so tracing them again in each
    pass's result was to be tested. D3 is one pass: the test, four rounds
    from each start, made the field worse after the first. At 0.16 mm the
    image does not show the fibre bundles, so the columns' direction rests
    on the layers and is checked by geometry; vessels and the user's marks
    are further checks that have not been made.
15. (2026-12-21) D4 is τ as a field on the grid with contrast compared
    between places, columns traced only afterwards, measured against D3's
    one pass. Its data term is the shift between neighbouring voxels'
    profiles, its regularity is on the change from the start field, and
    each level's mean change is held at 0. As designed it does not beat
    D3's one pass, and it is written up as it stands. The work stays on
    the patch; whole-hemisphere solving is not a concern of this plan
    now.
16. (2026-12-22) A second patch, at a centre of the user's choice, voxel
    (668, 219, 539), is run with the first patch's settings unchanged, as
    the test of the one-pass column fit without tuning, with the fit's
    noise floor from single echoes on both patches. Its outer face is
    slightly abraded; no rule is added for that.
17. (2026-12-22) After the second patch. The correct τ is also the
    correct unfolding: its levels are the laminae and its gradient lines
    are the columns, which are not the anatomical columns of cells and
    fibres. The comparison of contrast between places is taken from a
    published method and not designed again: whole profiles matched over
    a range of distances, measured once, solved for the whole field, with
    no named band, no seed and no anchor at the top (D5). The fields are
    measured per voxel, without columns.
