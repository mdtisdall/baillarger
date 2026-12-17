# One patch, from the outside in: the outer surface, then τ

State: a plan with the user's decisions, ready for a coordinator session
to implement. No code of this plan is written. The first patch
was looked at with scratch scripts (see "What the first look showed").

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
  choice). Labels: the three-echo excised dseg with the user's label edits.
- The patch is the "near" ribbon: the cortex that is connected to the
  centre through the cortex label within 5 mm. The path does not cross the
  WM, so the cortex of the next gyrus is not in the patch.
- Everything is computed in 3D in a box with a margin round the patch, and
  only the patch is judged. The first margin is 8 mm. Results within 2 mm
  of a box face are not used (the main plan's rule for boxes). The margin
  is tested: the same run in a larger box must give the same result in the
  patch.

## What the first look showed

Scratch scripts, whole right hemisphere and this patch (2026-12-17):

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

- **Grid.** Voxel indices (i, j, k) are those of the whole hemisphere.
  The voxel is h = 0.16 mm. Arrays of a run are on the box's grid, with
  the box's offset in the crop's sidecar (`crop/1`).
- **The box.** `crop.box_at_mm` round the centre voxel, size 26 mm (5 mm
  of patch and 8 mm of margin on each side: 163 voxels per axis). The
  larger box of the margin test is 34 mm.
- **Labels.** Cortex 42; WM is `labels.FILLED_LABELS["R"]`; outside is 0.
  Tissue is every label but 0. A piece of label 0 smaller than 64 voxels
  is tissue (a speck in the label, not the outside); its count is
  reported.
- **A surface field** φ is float32, positive in tissue and negative
  outside; the surface is φ = 0. Meshes are in scanner mm, written with
  `baillarger.gifti`.
- **τ** is in mm, 0 on the surface and negative in tissue; depth = −τ.
  A τ file is float32 on the box grid, NaN outside the domain.
- **Inputs** are paths that a script takes as arguments:
  - the labels: the three-echo excised dseg
    (`scratch/excisions-3echo/derivatives/…_desc-excised_dseg.nii.gz`);
  - the label edits: a copy of the user's review edits file (TSV and
    JSON), taken one time in work item 1, with its SHA-256 in the run
    record. The user's file is read, never written;
  - the echoes 1–3 (`~/data/baillarger/echoes/`);
  - the noise file of these echoes (`orient_noise.read_noise`). If no
    current one exists, `python -m baillarger.orient_noise` makes it.
- **Outputs** go to the directories that the script is given, under
  `scratch/patch-outside-in/<item>/`. Each run writes `run.json`: its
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
  cortex, which is the cortex label more than 3 voxels inside φ₀.
- For one echo, m_e = (L_e − I_e) / (L_e − B_e). For the three echoes
  together, with a_e = L_e − B_e, r_e = L_e − I_e and C the noise
  covariance of the echoes' magnitudes (the noise file's thermal SDs and
  their correlation; not the covariance of the log echoes that `orient`
  forms from them): m = aᵀC⁻¹r / aᵀC⁻¹a. Two variants are run:
  echo 1 alone, and the three echoes. m is not clipped.
- The band is the voxels within 4 voxels of φ₀ = 0
  (`antialias.signed_distance`). Outside the band the field keeps φ₀'s
  sign.
- The outside is the 6-connected part of {band, m > 0.5} ∪ {outside
  beyond the band} that holds a voxel beyond the band. A band voxel with
  m > 0.5 that is not in it is tissue (a dark vessel or band inside the
  cortex). This is the user's rule against the stria trap.
- φ₁ = 0.5 − m in the band (|0.5 − m| at the voxels that the last rule
  makes tissue), and ± 0.5 with φ₀'s sign beyond it.
- Reported: the voxels at the band's edge where φ₁ and φ₀ differ in sign
  (the band was too narrow there), and the voxels that the connection
  rule made tissue.
- For: a physical model; sub-voxel position from partial volume; local
  filters only, so the cost is linear and it runs in blocks and on the
  GPU.
- Against: dark vessels on the pia are connected to the outside and dent
  the surface (`orient`'s dark-outlier mask puts 73 % of the 0.32 mm rim
  in doubt); the superficial cortex is not at the mean tissue level, which
  shifts the half level; the Rician floor.

### S2: a smooth field with signs held only where the image is sure

`antialias.thin_plate` holds a sign at every voxel. S2 needs one addition
to it: an optional `free` mask of voxels that have no sign constraint.
This is a change to the package, in its own PR with its tests (a field
with `free` empty is bit-identical to today's; a free voxel between two
held ones takes the thin-plate value).

- The mask is S1's tissue (three echoes). The free voxels are the band
  voxels with 0.1 < m < 0.9.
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
band plus 2 voxels. Seeds: tissue where m < 0.1, outside where m > 0.9
and S1's connection rule holds. φ₃ = 0.5 − the probability of outside.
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

All measures are over the surface's patch: the vertices whose nearest
cortex voxel is in the patch.

- The outlines of all candidates over echoes 1 and 2, in three planes
  through the centre and at ± 1.5 and ± 3 mm from it. Also one
  `*_step-NNN.surf.gii` per candidate in one directory, for the viewer's
  `--sigma-dir`.
- The edge profile: echoes 1 and 2 along each vertex's normal, from
  −1 mm (outside) to +1 mm in steps of 0.04 mm, trilinear. Only vertices
  whose normal stays outside for 0.6 mm are used (their share is
  reported), so that the far bank of a narrow sulcus is not in the
  profile. From the pooled median profile, scaled between its two
  plateaus: the offset of the half level from 0, and the 10–90 % width.
  From each vertex's own profile: the half level's offset, as a map and
  as its spread.
- The signed offset of each candidate from S0 (`surface_remesh.closest_on`,
  signed by φ₀ at the vertex), as a map and as percentiles.
- Roughness: the angle between each vertex's normal and its neighbours'
  (median and 90th percentile; the white surface's 1.5°/3.7° is the
  reference). `mesh_checks.check_mesh` must report no crossing.
- Self-consistency: echo 1 against the three echoes; the box against the
  larger box (the surface offset in the patch).
- Where the candidates disagree by more than about a voxel: points on the
  pial edge that the user marks there, with each candidate's offset.

## Step 2: τ

The domain Ω is the voxels inside the surface (φ > 0) whose distance to
the surface is at most 6 mm. τ = 0 on the surface. The far edge of Ω and
the box's faces are free. The WM label is not used by D0, D1 and D2.
Where a column enters the WM label is recorded as an event; its depth
there is a map to look at.

Each candidate is run on the chosen surface and on S0, so that the effect
of the surface on τ is also a result.

Checks of the code (not of the method): on a plane surface, straight and
oblique to the grid, D0, D1 at ratio 1 and D2a–c give depth = distance
within 0.02 mm away from the box faces; on a sphere D0 is exact within
0.02 mm. These run with each candidate's script.

### D0: distance from the outer surface

Depth is the distance from each voxel centre to the mesh
(`surface_remesh.closest_on`). Columns are the straight lines to the
nearest surface point. `closest_on` looks at the k nearest faces; the run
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

- R1: D0 / (D0 + the distance to the WM label), in the cortex label. The
  first look used it.
- R2: the Laplace potential u in the cortex label inside the surface,
  u = 0 on the surface (the three-point boundary derivative at the
  crossing) and u = 1 at the WM label's voxel faces; a 7-point Laplacian
  solved by CG. The earlier objections were that it needs the outer
  boundary first and that it makes fused cortex look open; step 1 gives
  the boundary, and the patch has no fused cortex. Still against: it
  thickens the outer laminae on crowns, the wrong way.

### D1: arrival time under the data's metric

One pass of anisotropic fast marching from the surface (`fronts.march`).

- The data normal n̂ and its coherence c come from `orient.orient_arrays`
  on the box, with the cortex mask dilated by 0.48 mm (as the column top
  stage), then `streamlines.eigen`.
- The metric is `riemann_from_direction(n̂, 1 + (r − 1) c)`, and the
  identity where `orient` gives no value. Two runs: r = 1, which must
  reproduce D0 up to the stencil's error (a check), and r = 3 (the value
  of the earlier one pass).
- The sources are the voxels of Ω with a 6-neighbour outside the surface,
  each with its D0 as start time.
- For: it exists; the contrast steers the columns; an arrival time has no
  interior extremum, so the level sets are ordered and the columns do not
  cross away from shocks.
- Against: the metric bends paths but does not put a lamina on one level;
  `orient` is in doubt in the outer 0.3 mm; the heap is sequential, so at
  scale it needs another solver of the same equation.

### D2: a least-squares field from the top

The unknowns are τ at the voxels of Ω. One solve minimises a sum of
squared residuals that are linear in τ, by CG on the normal equations
with the pyamg preconditioner, as `streamlines.fitted_field` does from
the WM side (tolerance 1e-8). ĝ₀ is the unit gradient of the field
before: of −D0 for the first solve, of the last τ after that.

- **Pull**, on every 6-neighbour edge (i, j) of Ω along axis a:
  [(τ_j − τ_i)/h_a − ĝ₀·e_a] / σ_p, with ĝ₀ at the edge's midpoint.
  An edge from a voxel i to a neighbour outside the surface crosses the
  surface at the fraction θ of its length (from φ, linear): its residual
  is √θ [(0 − τ_i)/(θ h_a) − ĝ₀·e_a] / σ_p. The edge form has no
  checkerboard mode.
- **Alignment**, at every voxel with a data normal:
  √(κ c) (I − n̂n̂ᵀ) ∇τ, with ∇τ by central differences, and by the
  three-point derivative with the surface crossing next to the surface.
- **Smoothness** (D2b), at every voxel whose 3 × 3 × 3 stencil is in Ω:
  the components of P H P / (√2 σ_t), with H the Hessian of τ by second
  differences and P = I − ĝ₀ĝ₀ᵀ.
- **Equal volume** (D2c), at the same voxels: √w_eq (tr H − 2 ĝ₀ᵀHĝ₀).
- First values, from `global_tau_energy.py` on the branch
  `claude/tau-shell-cc08e1`: κ = 4, σ_p = log 2, σ_t = 1 mm⁻¹,
  w_eq = 0.569 / 2 mm² (that file divides by a patch area, which does not
  exist here; 1 mm² in its place is this plan's choice).
- The stages: D2a pull and alignment; D2b + smoothness; D2c + equal
  volume. Each stage is run for three solves (two lags). The run reports,
  per solve: the CG iterations, each term's share of the sum, the median
  and largest change of τ from the solve before, and the voxels left out
  of the second-order terms. The change is reported, not damped.

The terms on patch thickness and on pairs of roots are left out: they
belong to the bottom, which is not named.

- For: every solve is convex and linear in cost; it is the "solvable cost
  first" form, with the surface faults of the earlier runs taken away, so
  it tests the energy and not the coupling to Σ.
- Against: the scale bias (measured as |∇τ| against 1 and as depth against
  path length); a lagged solve is not a descent step; soft modes where
  only the pull acts (deep in Ω).

### D3: alignment of the profiles in the unfolded volume

The echoes are sampled along the columns of the best field so far into
(position on the surface, depth). `flatten.fit_warp` then shifts and
stretches each column's depth so that neighbouring profiles agree; the
result is written back as τ. This item starts only after the results of
D0 to D2 are read, and its details are written then.

- For: it applies the principle directly (contrast defines τ); the code
  exists; here every column starts at τ = 0 on a given surface, so the
  alignment of the tops, which was the hard part before, is given.
- Against: the warp has several minima and does not keep the order by
  itself; it is judged only after the columns are judged
  (columns before flattening).

### Not proposed, with the reason

- Tube front growth: 10–13 hours for 1 cm³.
- P2 tetrahedra, cut B-splines, prism shells, Omega_h: they hold τ behind
  a Σ that moves. Here the surface is fixed for the first comparison. If
  D2 shows that the voxel grid limits the result, the cut B-spline lattice
  of the τ-mesh plan is the next representation.
- Moving the surface by the τ energy: a later stage, after τ on a fixed
  surface is understood.
- The joint warp by QPBO: it solves the top and the levels together; here
  the top is given.

### Columns and the unfolded volume

- A column starts at each vertex of the surface's patch and follows
  −∇τ (for R1 and R2, the gradient of the fraction) into the tissue:
  second-order steps of 0.04 mm, trilinear gradient, to a depth of 4.5 mm
  or the edge of Ω. It records τ at each step and the step where it
  enters the WM label. Columns along which τ is not monotone are counted.
- Position on the surface: `viewer.flatmap.patch_flat_map` (LSCM) of the
  geodesic disc of 5 mm round the vertex nearest the centre voxel's
  closest surface point, with `distortion` reported.
- The unfolded volume: for each column, the three echoes at equal steps
  of depth (0.04 mm, 0 to 4.5 mm), found by interpolation along the path.
  For views it is put on a 0.16 mm grid of the flat position.
- "With the trend removed" means the log echo minus `orient`'s local
  level.

### Views and measures for τ

Each candidate's files carry a code letter; the key is a separate file,
so that the views can be shown with the candidates not named.

- Unfolded sections (depth against position, along the two axes of the
  flat map through the centre) and maps at depths of 0.5, 1.0, 1.5, 2.0
  and 2.5 mm, echoes 2 and 3 with the trend removed.
- How much of the image depth explains: 1 − (mean variance within a depth
  bin of 0.08 mm) / (variance), per echo, over the patch's columns down
  to the WM event.
- Its guards: the share of Ω's patch voxels where τ's gradient and D0's
  have a negative dot product (a fold); columns that are not monotone;
  the angle between ∇τ and n̂ where c ≥ 0.7 (median and 90th percentile).
- The darkest band: each column's echo 3 profile with the trend removed,
  averaged over the columns within 0.5 mm on the flat map; its interior
  minimum within 0.6 mm of the pooled profile's interior minimum. Columns
  with no interior minimum there are counted, not forced. Reported: the
  spread (IQR) of the minimum's depth, and its rank correlation with the
  surface's mean curvature smoothed at 1 mm. The sign of that correlation
  is the equal-volume test.
- Level shifts: the difference in the minimum's depth between columns
  less than 0.3 mm apart; the share above 0.16 and above 0.32 mm.
- The scale: |∇τ| over the patch (median, 5th and 95th percentiles), and
  depth against path length along the columns.
- The depth at the WM event, as a map on the flat position.
- The noise floor: for D2, the difference between the start from D0 and a
  start from D1; for all, the box against the larger box. A difference
  between candidates below it is not a difference.
- Time, peak memory, and the cost at 50 µm for a whole brain by analysis
  (operations and memory per voxel, and what a block needs from its
  neighbours).

## Work items

Each item is its own branch and PR. Scripts are in `prototypes/scripts/`
and take their paths as arguments. One file has one owner, so that
sub-agents can work at the same time.

1. **The patch** (first, alone; the others read its outputs).
   - `patch_lib.py`: the conventions above as code: reading the crop and
     the run record, sampling, the plane and sphere fields of the code
     checks.
   - `patch_crop.py`: the copy of the edits file; the crop
     (`crop.write_crop`) of both boxes; the near ribbon, as the arrival
     at most 5 mm from the centre voxel through the cortex label
     (`fronts.march`, identity metric, the cortex label as the mask).
   - `patch_first_look.py`: the two scratch scripts of the first look
     (`scratch/outside-in/proto.py` and `patch.py`), tidied.
   - Done: the crop set, the patch mask and its volume, and the three
     plane views with the patch outlined.
2. **The surfaces.** In parallel after item 1:
   - `patch_surface_s0.py` and `patch_surface_s1.py` (one owner; S1 reads
     S0's field);
   - `antialias.thin_plate`'s `free` mask with its tests, as its own PR
     to the package; then `patch_surface_s2.py`;
   - `patch_surface_s3.py`;
   - `patch_surface_measures.py`: the measures and figures of step 1.
   - Each surface run writes `field.nii.gz`, `surface.surf.gii` and
     `run.json`. S2 and S3 read S1's `m.nii.gz`.
   - Done: all candidates on both boxes, the measures and views, and the
     results file.
3. **τ.** In parallel, on S0 as soon as item 2 has it; again on the
   chosen surface when the planning session names it:
   - `patch_tau_d0.py` (D0 and R1); `patch_tau_r2.py`; `patch_tau_d1.py`;
     `patch_tau_d2.py`;
   - `patch_columns.py`: the columns, the flat map, the unfolded volume;
   - `patch_tau_measures.py`: the measures and figures of step 2.
   - Each τ run writes `tau.nii.gz` and `run.json`.
   - Done: all candidates on S0 and the chosen surface, both boxes, the
     measures and views, and the results file.
4. **D3**, after the results of item 3 are read.
5. What goes into the package, with format specs (BIDS names, sidecars),
   is decided from the results.

## How the work is run

A coordinator session implements the work items, with sub-agents for the
parallel parts. The session that wrote this plan (the planning session)
answers its questions and reads its results. The user sees the results
through the planning session.

- **The coordinator** follows the project's workflow (`CLAUDE.md`, the
  `start-task`, `parallel-agents` and `ship` skills): one worktree and
  branch per item, one dependency sync before sub-agents start, sub-agents
  with no git writes, every sub-agent diff read before the checks, PRs
  opened without waiting, no merge.
- **Results, not conclusions.** For items 2 and 3 the coordinator writes
  `results.md` in the item's scratch directory: what was run, the tables
  of the measures, the list of figures, every deviation from this plan,
  every failure, and every assumption it made. It does not rank the
  candidates, change a setting to improve a result, or leave a failed run
  out. The planning session interprets the results and writes the report.
- **Questions go to the planning session**, by a message to it, with the
  item, the file, what the plan says, what was found, and the choices.
  The coordinator goes on with the parts that the question does not
  block. It asks when:
  - the plan is unclear or two parts of it disagree;
  - a named function does not do what the plan says;
  - a code check fails, or a result looks wrong and the cause is not a
    bug that it can show;
  - a step needs a new dependency, a change to the package beyond the
    `free` mask, or a change to a format;
  - a run would need more than 16 GB or 30 minutes;
  - anything would write to `~/data/baillarger` or to the user's edits
    file, or would start or change a viewer that the user has open.
- **Stops.** After item 1's PR: a message, and go on. After item 2's
  results: a message; item 3 goes on with S0 and waits for the chosen
  surface. After item 3's results: stop.
- **Runs.** Heavy runs go under `scripts/memguard`, one at a time, with a
  cap of about 1.5 × the expected peak. The boxes are small (4.3 and
  9.6 million voxels), so most runs are not heavy; two small measured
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
