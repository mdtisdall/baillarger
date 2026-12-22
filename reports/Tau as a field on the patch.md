# τ as a field on the patch

**Question.** Can τ be corrected directly as a field on the voxel grid, by
the rule that the same contrast has the same τ at places near each other?
This is candidate D4 of `docs/plans/patch-outside-in.md` (work item 5). It
is measured against D3's one pass, which applies the same rule along fixed
columns. D3 has its own report: `reports/Column fit on one patch.md`.

**Status.** Two checks of the data term, then 8 runs from the start field
D0 (distance from the outer surface), all on one patch and one surface
(S2c). Not run: the start from D2a-wO, the identity check, and the run with
voxels left out. No weight was chosen. The code is a prototype in
`prototypes/scripts/`.

**Short answer.**

- As designed, D4 does not beat D3's one pass.
- The first data term (the image as a function of τ in a neighbourhood)
  cannot see a tilt of the levels. It was dropped before any solver.
- The second data term (shifts between the profiles of neighbouring
  voxels) finds D3's pattern of correction, with noise.
- The solve needs a gauge. Without it the levels compress at every
  iteration, because that lowers the shifts.
- With the gauge the compression becomes local. Data rows in mm instead of
  τ do not stop it.
- In every run with the gauge, echo 3 explained by depth (all columns) is
  highest after the first solve. The best is 0.926; D3's one pass has
  0.928, D0 0.906. Echo 3 is held out: no solve uses it.
- After one solve at the loose weights that give 0.926, the field is rough
  in direction: ∇τ is 15° to 18° from the layer normal, against about 7° for
  D0 and D3. Of 11,637 columns, 902 to 3,259 are not monotone, and many
  merge.
- Why the iteration fails at the looser weights is not known.

## The code

| File | What it does |
|---|---|
| `patch_d4_check.py` | The check of the first data term: its raw step against D3's correction. |
| `patch_d4_check2.py` | The check of the second: pair shifts against the differences of D3's correction. |
| `patch_d4_lib.py` | The domain, the profiles, the pairs, the regularity, the gauge, the solve. |
| `patch_d4.py` | One run. |
| `patch_d4_measures.py` | Every iteration beside the references: tables, curves, flat maps. |
| `patch_laminar.py` | The laminar images. |

## Terms

- **u** = −τ, the depth coordinate below the surface. D0's u is in mm. The
  other fields' u is close to mm, but it is not a length.
- **The references.** D0: distance from the surface. D2a-wO: a least-squares
  field with the data normal, from the top. D3 one pass: D0 corrected by
  aligning the profiles of its columns, once.
- **SD edge, SD band.** The spread over the columns of the coordinate at the
  contrast edge (grey to white) and at the dark band. Lower is better.
- **Echo 3, echo 1 explained.** The share of the raw echo's variance that
  depth explains on the field's own columns. The features of the data terms
  are echoes 1 and 2, so only echo 3 is held out.
- **∇τ to n̂.** The median angle between the field's gradient and the layer
  normal measured from the image.
- **Area ratio.** The columns' area at u = 2 over their area at the surface,
  median over the tenth of the columns whose surface curves most like a
  crown. Near 0 means that columns merge.
- **Weights** are given as (μ_t, μ_n, ν): smoothness along the levels,
  smoothness across them, and the pull of |∇τ| to the start field's.

## The first data term cannot see a tilt

**The term.** At a voxel, f(t) is the mean of a feature over the voxels
within 1 mm, by their τ. The row says that the voxel's feature should be f
at its own τ, so its raw step is (I − f(τ)) / f′(τ).

**The check.** The raw step on D0, with no solve, against D3's one-pass
correction, on 174,821 voxels.

- Over all voxels the weighted correlation is −0.006. The best band (u 0.08
  to 0.8) has 0.25. The slopes by band are −0.08 to 0.37.
- Against D3's correction *less its mean over the same 1 mm ball*, the
  slopes by band are 0.32, 0.46, 0.05, 0.35, 0.19 and −0.46, and 0.30 over
  all voxels. The correlations stay weak (0.19 at most).

![The first form's check](figures/tau-field-patch/first-form-maps.png)

*Flat maps at u = 1.2, 2.0 and 2.8. Rows: D3's correction; D3's correction
less its ball mean; the raw step at the nearest voxel; its weighted mean
within 0.5 mm; the weight.*

**The reason.** The profile is made from the field that it is to correct, so
the row reads a voxel's correction less the mean correction of its
neighbourhood. Where the levels are tilted against the layers, the
correction is linear across the ball. Its mean over the ball is then the
value at the centre, and the row reads zero. The term sees the curvature of
the correction, not its gradient, and D3's correction is smooth over several
mm. The argument is geometric. The table is consistent with it, but the
weak correlations do not prove it.

## The second data term: shifts between neighbours

**The term.** Each voxel has a profile along the field's gradient line
through it. D3's estimator (`flattening.pair_shifts`) gives the shift s
between the profiles of two face neighbours. The row is δ(x) − δ(y) = −s.

**The check.** The shifts on D0 against the differences of D3's correction,
over 412,870 pairs with weight.

| band (u) | slope, read along the lines | correlation |
|---|---|---|
| 0.08–0.8 | −1.24 | −0.33 |
| 0.8–1.6 | −1.06 | −0.28 |
| 1.6–2.4 | +0.72 | +0.27 |
| 2.4–3.2 | −1.06 | −0.37 |
| 3.2–4.0 | −1.55 | −0.57 |
| 4.0–4.48 | −1.88 | −0.67 |
| all | −1.08 | −0.38 |

- The expected slope is −1. Five of six bands have the expected sign.
- The band 1.6–2.4 has the opposite sign. The reason is not known, and no
  special case was made for it.
- Read at the voxels instead of along the lines, the relation is weak
  (slope −0.32, correlation −0.10).
- D3's correction is a reference here, not the truth.

## The solver

One unknown for each of the 149,271 voxels round D0's columns; 0 at the
surface. Each iteration takes the shifts and directions from the current
field, does one sparse least-squares solve, and updates the field.

- The regularity is on τ − τ_start. In a first run it was on each
  iteration's own increment. Each iteration then forgot the one before, and
  the coordinate drifted.
- Pairs whose axis is within 30° of ∇τ give no row (all runs but the
  baseline). Both voxels are on nearly one line, so their shift is near 0 by
  construction. At the baseline's weights this changes little.
- **The gauge**: one more row for each level of the current field, that the
  mean of τ − τ_start over the level's voxels is 0. The mean is over voxels,
  so a level is weighted by its volume at that depth.

## The runs

| run | weights | gauge | data rows in | iterations |
|---|---|---|---|---|
| incr | 10, 1, 1 | no | τ | 4 (regularity on the increment; replaced) |
| baseline | 10, 1, 1 | no | τ | 8 |
| baseline, no normal pairs | 10, 1, 1 | no | τ | 4 |
| A | 1, 0.1, 0.1 | no | τ | 8 |
| A-g | 1, 0.1, 0.1 | yes | τ | 8 |
| A-g-mm | 1, 0.1, 0.1 | yes | mm | 8 |
| B-g | 0.1, 0.01, 0.01 | yes | τ | 2 |
| C-g | 0.01, 0.001, 0.001 | yes | τ | 2 |

![Every iteration](figures/tau-field-patch/curves.png)

*Every iteration of every run but incr.*

### The fields side by side

All columns (11,637). Folds are voxels of the patch.

| field | SD edge | SD band | echo 3 | echo 1 | folds | \|∇τ\| p50 / p95 | not monotone | ∇τ to n̂ | area ratio |
|---|---|---|---|---|---|---|---|---|---|
| D0 | 0.325 | 0.102 | 0.906 | 0.660 | 0 | 1.00 / 1.01 | 0 | 7.0° | 0.43 |
| D2a-wO | 0.206 | 0.081 | 0.914 | 0.701 | 0 | 0.97 / 1.10 | 0 | 3.2° | 0.45 |
| **D3 one pass** | **0.154** | **0.158** | **0.928** | **0.779** | **93** | **1.06 / 1.81** | **0** | **6.9°** | **0.40** |
| baseline, it 8 | 0.254 | 0.127 | 0.911 | 0.694 | 0 | 0.98 / 1.08 | 0 | 6.4° | 0.44 |
| A, it 8 | 0.341 | 0.326 | 0.911 | 0.759 | 222 | 0.73 / 1.06 | 2,233 | 13.6° | 0.00 |
| A-g, it 1 | 0.299 | 0.136 | 0.920 | 0.730 | 0 | 1.02 / 1.18 | 0 | 8.4° | 0.28 |
| A-g, it 8 | 0.370 | 0.178 | 0.898 | 0.661 | 41 | 1.06 / 1.47 | 198 | 9.8° | 0.04 |
| A-g-mm, it 1 | 0.320 | 0.144 | 0.920 | 0.734 | 0 | 1.02 / 1.19 | 0 | 8.5° | 0.27 |
| A-g-mm, it 8 | 0.298 | 0.200 | 0.900 | 0.701 | 304 | 1.10 / 1.73 | 2,922 | 9.8° | 0.01 |
| B-g, it 1 | 0.304 | 0.141 | 0.926 | 0.760 | 17 | 1.06 / 1.37 | 902 | 15.1° | 0.04 |
| B-g, it 2 | 0.220 | 0.138 | 0.916 | 0.717 | 18 | 1.09 / 1.51 | 1,666 | 17.8° | 0.00 |
| C-g, it 1 | 0.292 | 0.131 | 0.926 | 0.758 | 58 | 1.08 / 1.48 | 3,259 | 18.0° | 0.01 |
| C-g, it 2 | 0.213 | 0.132 | 0.921 | 0.628 | 256 | 1.13 / 1.72 | 7,226 | 22.7° | 0.00 |

- A's coordinate is about a quarter compressed, so its spreads are
  understated.
- D4 is better than D3's one pass on some rows: A-g after one solve has a
  narrower dark band (0.136 against 0.158), no folds, and less stretch.
- **Merged columns flatter a field.** They count the same voxels many
  times. Read the echo and spread values of B-g, C-g and the late iterations
  with that in mind.
- The arrival angle at the contrast edge (median / 90th percentile) is
  7.8° / 26.6° for D3, 11.8° / 25.6° for D0, 14.1° / 33.4° for B-g after one
  solve and 15.3° / 36.2° for C-g.

### The baseline settles, near its start

The step (95th percentile of |δ|) falls from 0.194 to 0.007 in 8 iterations.
There are no folds, and every column is monotone. The shifts' weighted rms
falls only from 0.110 to 0.106: these weights hold the field near D0.

### Without the gauge the levels compress

In A the median |∇τ| falls from 1.00 to 0.73, and the median coordinate at
the contrast edge to 1.73. The shifts' rms falls from 0.110 to 0.063, but
divided by the median |∇τ| only from 0.110 to 0.087. Most of the apparent
gain is compression.

### With the gauge the compression is local

A-g holds every level's mean to 6e-5, and the median coordinate at the edge
stays (2.65 after 8 iterations). But the steps do not shrink (0.371 at
first, 0.224 to 0.334 later), folds grow from 0 to 41 voxels, and echo 3
falls from 0.920 to 0.898.

One side of the patch compresses, and a strip near the centre stretches to
keep the mean. Median |∇τ| at 1–2 / 2–3 mm of D0's depth:

| field | right side | strip | folds on the right |
|---|---|---|---|
| D3 one pass | 1.03 / 0.85 | 1.14 / 1.43 | 23 |
| A-g, it 1 | 0.94 / 0.90 | 1.06 / 1.09 | 0 |
| A-g, it 8 | 0.68 / 0.80 | 1.12 / 1.34 | 1 |
| A-g-mm, it 1 | 0.94 / 0.89 | 1.07 / 1.10 | 0 |
| A-g-mm, it 8 | 0.73 / 0.75 | 1.23 / 1.65 | 86 |

The strip has 9,969 voxels at 1–3 mm and the right side 2,264, so a small
stretch of the strip can pay for a large compression on the right.

![Sections through D0, D2a-wO, D3 and A-g](figures/tau-field-patch/sections-A-g.png)

*Echo 3 in the section through the centre, one grey range. Left to right:
D0, D2a-wO, D3 one pass, A-g after 1, 4 and 8 iterations. Orange: the entry
into the white matter label. The flat blocks on the right of the last panels
are merged columns.*

![A-g after 8 iterations](figures/tau-field-patch/laminar-A-g-it8.png)

*A-g after 8 iterations. Top: echoes 2 and 3 at constant depth, each image
with its own grey range. Below: sections. Areas of one grey value are
columns that have merged.*

### Rows in mm do not stop it

A-g-mm divides each data row by the pair's own |∇τ|, so that a region no
longer lowers its misfit by compressing. The right side compresses about as
much as in A-g, the strip stretches more, and folds reach 304. So the units
of the rows are not the cause, or not the only one. The limit of this test:
the shifts are still measured on profiles in τ, with the estimator's bound
and widths in τ.

### One solve at looser weights

B-g and C-g after one solve have D3's main pattern of correction at u = 2.8,
with noise at the scale of a voxel. The correction is stronger than D3's on
the right and weaker in the strip.

![One solve of B-g and C-g beside D3](figures/tau-field-patch/maps-one-solve.png)

*τ − τ_D0 at u = 1.2, 2.0 and 2.8. Rows: B-g and C-g after one solve, D3's
one pass.*

Echo 3 comes close to D3's (0.926), but the edge stays twice as wide (0.304
and 0.292 against 0.154). A second solve narrows the edge to 0.220 and
0.213, and echoes 1 and 3 fall.

![C-g after one solve](figures/tau-field-patch/laminar-C-g-it1.png)

*C-g after one solve, drawn as above. Shown because its edge is narrower
than B-g's, not as a choice of weights.*

### The bottom of the sulcus

Echo 3 explained, on the 1,164 columns at the bottom of the sulcus:

| field | it 1 | it 2 | last |
|---|---|---|---|
| D0 / D2a-wO / D3 | 0.906 / 0.918 / 0.924 | | |
| A-g | 0.916 | 0.909 | 0.910 (it 8) |
| A-g-mm | 0.915 | 0.908 | 0.910 (it 8) |
| B-g | 0.920 | 0.917 | |
| C-g | 0.921 | 0.930 | |

C-g is the exception to "highest after the first solve": here its second
solve is higher, and above D3. A third of these columns (390) are then not
monotone, so this is not read as a gain.

## What is shown, and what is not

**Shown, on this patch and from D0:**

- the second data term without a gauge lowers its misfit by compression;
- the gauge holds the levels' means and not the local scale;
- rows in mm do not stop the local compression;
- with the gauge, echo 3 over all columns is highest after the first solve,
  at all three weights and in both units;
- over all columns, no D4 field has a contrast edge as narrow as D3's, or
  echo 3 or echo 1 explained as well.

**Only consistent with the data:**

- *The lagged iteration is unstable with this estimator.* The falls after
  the first solve fit this. But the baseline's iteration settles, so it
  depends on the weights, and no run isolates the cause.
- *The first form's failure is its blindness to a tilt.* The argument is
  geometric, and the correlations are weak.
- *The rough direction comes from noise in the shifts.* It grows as the
  weights loosen, and the maps show noise at the scale of a voxel. No run
  separates noise from a real local correction.

**Not known:**

- why the looser weights fail when iterated;
- why the pair shifts have the opposite sign to D3's in the band 1.6–2.4;
- what happens from D2a-wO, or on voxels left out of the data;
- whether another patch behaves the same.

## By role and estimator

| Role | Estimator | Result |
|---|---|---|
| The same contrast has the same τ at places near each other | The image as a function of τ in a 1 mm ball | Failed: it does not see a tilt |
| The same | Pair shifts between face neighbours (`pair_shifts`) | Finds D3's pattern, with noise; no gain over D3 after one solve |
| Holds the scale | Weak pull of \|∇τ\| to the start's (ν) | Failed at (1, 0.1, 0.1): the levels compress |
| The same | Each level's mean change is 0, over voxels | Holds the mean; does not hold the local scale |
| Turns shifts into a field | Lagged least squares on voxels | Settles near D0 at (10, 1, 1); gets worse with iteration at the looser weights |

The principle, that the same contrast has the same τ at places near each
other, is not refuted: D3's one pass uses it and is the best field here on
the contrast edge and on both echoes. Nor is a field as the unknown. What
did not work is this estimator between single neighbouring voxels, with this
regularity, iterated.
