# One patch, from the outside in: the outer surface, then τ

State: a plan for review. No code of this plan is written. The first patch
was looked at with scratch scripts (see "What the first look showed").

## Goal

Find out, in one small patch of cortex, whether the laminar analysis is
feasible, without first solving the geometry of the whole hemisphere.

The order of the work is turned round. Until now the top surface Σ was
grown outward from the white surface, and τ was solved together with it.
In this plan:

1. the outer surface of the cortex comes first, from the cortex label and
   the image;
2. a fused sulcus in the patch gets a cut that a person makes or accepts;
3. τ is grown inward from that surface, in the patch only.

The plan names the algorithms to implement for steps 1 and 3, and how to
compare them. It does not pick a winner: the comparison does that.

What this plan does not do: the topology of Σ on the hemisphere, contacts
with no person, excisions, and scale. That work continues on its own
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
- Later patches, in this order: a patch that has a fused sulcus (the cut,
  step 2); a patch of V1 with a visible stria (a known band to follow).
  The user picks them in the viewer.

## What the first look showed

Scratch scripts, whole right hemisphere and this patch (2026-12-17):

- Thickness from the outside, T = distance to the outside + distance to
  the WM labels, has a median of 2.6 mm over the cortex label. 7.9 cm³ of
  179.7 cm³ has T above 4 mm. Thick cortex is a small share.
- The ridge of the WM distance inside the cortex label runs down the
  middle of the fused sulcus that was checked. It is a proposal for a cut,
  not a result: the ridge is the middle between the two WM faces, and the
  reports found the contact up to about 0.6 mm from that middle where the
  banks differ in thickness (`reports/Seismic flattening for cortical
  layers.md`, finding 11).
- In the patch there is no ridge voxel and no label other than cortex, WM
  and outside. A fused sulcus with a ridge lies just outside the patch,
  inside the box.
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

## Step 1: the outer surface

All candidates give one scalar field on the voxel grid whose zero level is
the surface. `mesh.marching_tetrahedra` makes the mesh. So every candidate
has no self-intersection by construction, and no candidate moves mesh
vertices.

### S0: the label's face (the baseline)

The antialiased field of the outside mask (`antialias.thin_plate` on
label 0 after the edits), marched at 0.

- For: it exists; it is the start of every other candidate; the bias of
  the label becomes a number (the offset of the other candidates from it).
- Against: it carries the label's bias of 1–3 voxels and its filled
  channels.

### S1: the half level of the medium fraction

The medium has almost no signal, so near the surface a voxel's magnitude
is close to (1 − m) × the local tissue level, with m the medium's share
of the voxel. The field is m − 0.5.

- The local tissue level: a robust mean of the echo over the cortex label
  within about 1 mm, without the voxels at the label's rim.
- Echo 1 first. Then all three echoes with the noise weights that `orient`
  uses (C⁻¹); the top-from-contrast prototype found that these weights
  help.
- Only the part of {m > 0.5} that is connected to labelled outside counts
  as outside, and only within a band round S0. This is the user's rule
  against the stria trap.
- For: a physical model with one free scale; sub-voxel position from
  partial volume; local filters only, so the cost is linear and it runs in
  blocks and on the GPU.
- Against: dark vessels on the pia are connected to the outside and dent
  the surface (`orient`'s dark-outlier mask puts 73 % of the 0.32 mm rim
  in doubt); the superficial cortex is not at the mean tissue level, which
  shifts the half level; the Rician floor.

### S2: a smooth field with signs held only where the image is sure

`antialias.thin_plate` as it is, with one change to its input: signs are
held at voxels where S1 is sure (m below about 0.1 or above about 0.9),
and the field is free in the partial-volume rim, with a data term that
pulls its zero to m = 0.5.

- For: it bridges vessel dents and noise with the same solver and the
  same band-only cost as the white surface (`docs/scaling.md`).
- Against: thin-plate smoothing can round a sharp sulcus bottom and close
  a slot narrower than its scale. The measure for this is the offset from
  S1 at slots.

### S3: two classes by the random walker

`label_grow.grow`'s random walker (scikit-image, BSD) in a band round S0.
Seeds: sure tissue and sure medium from S1. The field is the probability
of outside − 0.5.

- For: the code exists and follows contrast between seeds; it gives a
  probability, which the segmentation must give in the end.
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

- The outlines of all candidates over echoes 1 and 2 in the viewer's
  volume pane, in three planes (`--sigma-dir` shows surfaces by step).
- The edge profile: echo 1 against the signed distance to the surface,
  over the patch. A well-placed surface gives a step at 0. Its 10–90 %
  width, and the offset of its half level from 0, compare the candidates
  with no ground truth.
- The signed offset of each candidate from S0, as a map on the surface.
- Roughness: the angle between neighbouring normals (the white surface's
  1.5°/3.7° is the reference). `mesh_checks.check_mesh` must report no
  crossing.
- Points on the pial edge that the user marks in the patch: the median
  offset and the share within one voxel.
- Self-consistency: echo 1 against echo 2; the box against the larger box.

## Step 2: the cut at a fused sulcus

Not needed in the first patch. It is tested at the fused sulcus beside it
and in the second patch.

- **C0, paint.** The user paints label 0 with the existing brush; the edit
  goes into the label edits file. Step 1 then moves the faces of the cut
  to the contrast. Against: a painted line takes away at least one voxel
  (0.16 mm) of tissue from the two tops, which is of the order of layer I.
- **C1, the ridge as a proposal.** The ridge of the WM distance inside the
  cortex label is shown as a proposal that the user accepts, moves or
  refuses, as the grow brush's proposals. Against: the ridge is the middle
  between the WM faces, not the contact.
- **C2, the proposal moved to the dark sheet.** Within a band round C1
  (about 0.8 mm), a minimum-cost surface on the darkness of the weighted
  echoes, tied at its border to labelled outside, with the measured bound
  on the slope between neighbours (the first-pia horizon's form, on our
  own max flow). The band and the tie to labelled outside are the guards
  against the far stria. The user still accepts each cut.

Open: a cut should have no thickness (two tops in one voxel are a contact,
gap h/4). A set of voxel faces would hold that; `label-edits/1` holds
voxels only. The first test uses C0 and measures what the lost voxel does
to the outer band; a face format is decided after that.

## Step 3: τ

Domain: the tissue behind the outer surface in the box, the cortex label
and the WM behind it by a margin. τ = 0 on the surface. The WM label is
not a boundary condition. Where a column passes the WM label's face is
recorded as an event; its depth there is a map to look at.

Each candidate is run on the chosen surface and on S0, so that the effect
of the surface on τ is also a result.

### D0: distance from the outer surface

Depth is the exact Euclidean distance to the surface. Columns are the
straight lines to the nearest surface point.

- For: it is the model with the pull alone; exact, linear cost, blocks and
  GPU; no setting. It is the start field for D2 and D3.
- Against: level sets are offsets of the surface. Behind a crown the
  offsets focus, and the distance has a shock within the cortex if the
  crown is tight. It is distance, not equal volume, so a band's depth
  should move with curvature.

### R1 and R2: two-surface depths, as references only

These name a bottom (the WM label's face), which the model does not. They
are the forms that other tools use, so they say how far a simple method
goes.

- R1: relative depth, distance to the outside / (distance to the outside +
  distance to the WM). The first look used it.
- R2: the Laplace potential between the outer surface and the WM face.
  The earlier objections were that it needs the outer boundary first and
  that it makes fused cortex look open; with step 1 and step 2 done, both
  are met. Still against: it thickens the outer laminae on crowns, the
  wrong way.

### D1: arrival time under the data's metric

One pass of anisotropic fast marching from the surface (`fronts.march`),
with the metric from `orient`'s data normal (`riemann_from_direction`):
cheap along the normal of the laminae, costly across it.

- For: it exists; the contrast steers the columns; an arrival time has no
  interior extremum, so the level sets are ordered and the columns do not
  cross away from shocks.
- Against: the metric bends paths but does not put a lamina on one level;
  `orient` is not defined outside the cortex label and is in doubt in the
  outer 0.3 mm, so the metric is isotropic there; the heap is sequential,
  so at scale it needs another solver of the same equation.

### D2: a least-squares field from the top

τ on the voxels of the domain, τ = 0 on the surface with the three-point
boundary derivative, and a sum of quadratic residuals that one sparse CG
solve minimises (`streamlines.fitted_field` does this from the WM side
with pyamg and CG; this is its form anchored at the top). The terms come
in one at a time, and each stage is a result:

- D2a: alignment to the data normal, weighted by coherence, and the pull
  |∇τ − ĝ₀|² with ĝ₀ the direction of the start field D0;
- D2b: + tangential smoothness of the level sets;
- D2c: + the equal-volume term in its scaled form, (Δτ − 2ĝᵀHĝ)².

The terms on patch thickness and on pairs of roots are left out: they
belong to the bottom, which is not named.

- For: every solve is convex and linear in cost; it is the "solvable cost
  first" form, with the surface faults of the earlier runs taken away, so
  it tests the energy and not the coupling to Σ.
- Against: the scale bias (measured as |∇τ| against 1 and as depth against
  path length); a lagged solve is not a descent step, so a second and
  third lag are run and the change is reported, not damped; soft modes
  where only the pull acts (deep in the WM margin).

### D3: alignment of the profiles in the unfolded volume

The echoes are sampled along the columns of the best field so far into
(position on the surface, depth). `flatten.fit_warp` then shifts and
stretches each column's depth so that neighbouring profiles agree; the
result is written back as τ.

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
  the top is given. It can return at a patch with a contact.

### Columns and the unfolded volume

- Columns: integrate −∇τ from the surface into the tissue
  (`streamlines`), to the edge of the domain.
- Position on the surface: a flat map of the surface patch
  (`viewer.flatmap.patch_flat_map`, a geodesic disc of at most 5 mm).
- The unfolded volume: the echoes at (flat position, depth).

### Views and measures for τ

Shown to the user with the candidates not named.

- Unfolded sections (depth against position along two directions) and
  maps at fixed depths, echoes 2 and 3 with the trend removed.
- How much of the image depth explains: 1 − (variance within a depth) /
  (variance), per echo. With its guards: the map covers the ribbon one to
  one (the sign of the Jacobian; no fold), and the angle between ∇τ and
  the data normal where coherence is at least 0.7 (median and 90th
  percentile), because a uniform tilt also gives smooth profiles.
- The depth of the darkest band in each column: its spread over the patch
  from raw depth to τ, and its rank correlation with the surface's
  curvature. The sign of that correlation is the equal-volume test.
- Level shifts between neighbouring columns of more than 1–2 voxels
  (no faults).
- |∇τ| against 1, and depth against path length (the scale bias).
- The difference between two starts, and between the box and the larger
  box. This is the noise floor; a difference between candidates below it
  is not a difference.
- Time, peak memory, and the cost at 50 µm for a whole brain by analysis.

## Order of the work

Each item is its own branch and PR. Scripts go to `prototypes/scripts/`
and take their paths as arguments. A report with its figures follows items
2, 3 and 5.

1. The patch: the crop with its margin (`baillarger.crop`), the near
   ribbon, and the scratch scripts of the first look as tracked
   prototypes.
2. The surface candidates S0–S3 with their views; the user's review.
3. τ: D0, R1, R2, D1, D2a–c, the columns, the unfolded volume and the
   views; the user's review.
4. D3 on the best columns.
5. The cut (C0–C2) at the fused sulcus beside the patch; then the second
   and third patches.
6. What goes into the package, with format specs (BIDS names, sidecars),
   is decided from the results.

## Open questions for the user

1. Is the patch right: the cortex connected to the centre within 5 mm
   through the cortex label?
2. May R1 and R2 name the WM label's face as a bottom, as references only?
3. Will you mark points on the pial edge in the patch for the surface
   comparison, or should the comparison rest on the edge profile alone?
4. The cut: start with painted voxels and measure the loss, or decide a
   face format first?
5. Which patches come second and third?
