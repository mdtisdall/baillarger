# Column fit on one patch

**Question.** On one small patch of cortex, does it help to correct τ so
that the same contrast has the same τ at neighbouring places? The fit
tested here (D3) keeps the columns of a start field and changes the depth
along each of them.

**Status.** Work item 4 of `docs/plans/patch-outside-in.md`, which
defines the method and the measures. One patch of one hemisphere, 11,637
columns, one outer surface (S2c). The code is a prototype in
`prototypes/scripts/patch_d3*.py`.

**Short answer.**

- One pass of the fit is the best τ result on the patch by how well depth
  explains the raw echoes: 0.93 of echo 3's variance, against at
  most 0.92 for the fields that do not compare places. Echo 3 is
  not used by the fit.
- It flattens the grey-to-white edge. The SD of the edge's coordinate
  falls from 0.33 to 0.15 from one start and from 0.21 to 0.15 from the
  other.
- The gain is at the edge. At the depths of the dark band, echo 3 is
  explained no better than before.
- The dark band becomes less even in τ: its SD rises from 0.10 to 0.16
  and from 0.08 to 0.13. As a fraction of the thickness it becomes more
  even.
- The two starts come closer together but do not become the same field.
- The direction of the columns is not shown to improve.
- Repeating the pass on new columns traced in the result makes the field
  worse.

## Terms

- **D0**: depth is the distance from the outer surface. No image is used.
- **D2a-wO**: a least-squares field whose levels follow the local
  direction of the layers in the image, n̂. No label is used.
- **D3-D0** and **D3-wO**: one pass of the column fit from D0 and from
  D2a-wO (in full, D3-D0-e0.2-w2 and D3-wO-e0.2-w2).
- **u**: the start field's coordinate along a column, −τ. For D0 it is in
  mm. For the other fields it is in arbitrary units near mm.
- **λ**: the level that the fit gives to a depth. **r** = u − λ at a
  level: the fit's correction.
- **ε**: the stiffness of r along a column. **μ**: the smoothness of r
  across neighbouring columns.
- **Edge**: the grey-to-white contrast edge of each column, found in
  echo 1 near the entry into the white-matter label.
- **Band**: the dark band of each column, found in echo 3.
- **EV**: the share of an echo's variance that depth explains.
- **Reversal**: a column where the fit breaks the order of depth at some
  level. **Fold**: a voxel where ∇τ points against D0's direction.

The features of the fit are echoes 1 and 2. Echo 3 is held out.

## One pass beside its start fields

The four fields, each with its own columns traced in it:

| measure | D0 | D2a-wO | D3-D0 | D3-wO |
|---|---|---|---|---|
| echo 3 EV, raw, to the edge + 0.5 | 0.906 | 0.914 | 0.928 | 0.929 |
| echo 1 EV, raw, to the edge + 0.5 | 0.660 | 0.701 | 0.779 | 0.781 |
| echo 3 EV, trend removed, to the edge + 0.5 | 0.710 | 0.737 | 0.719 | 0.699 |
| the same, pooled over the samples | 0.730 | 0.756 | 0.754 | 0.758 |
| SD of the coordinate at the edge | 0.325 | 0.206 | 0.154 | 0.149 |
| SD of the coordinate at the band | 0.102 | 0.081 | 0.158 | 0.129 |
| band as a fraction of the thickness, IQR | 0.100 | 0.083 | 0.050 | 0.050 |
| band's fraction against curvature, ρ | −0.83 | −0.81 | −0.46 | −0.55 |
| band against edge: slope / ρ | 0.02 / 0.05 | −0.19 / −0.53 | 0.15 / 0.14 | 0.17 / 0.26 |
| angle of ∇τ to n̂, median / p90 | 4.2° / 11.1° | 2.3° / 5.2° | 5.3° / 11.0° | 5.0° / 9.8° |
| \|∇τ\|, p5 / p50 / p95 | 0.99 / 1.00 / 1.01 | 0.84 / 0.97 / 1.10 | 0.77 / 1.06 / 1.81 | 0.72 / 1.00 / 1.64 |
| folds, of 44,472 voxels | 0 | 0 | 93 | 115 |
| columns that are not monotone | 0 | 0 | 0 | 0 |

![The section of echo 3 in the start fields and after one pass](figures/column-fit-patch/sections-one-pass.png)

*Raw echo 3 against the coordinate, the same section, one grey range.
Orange: the entry into the white-matter label. The figure also shows the
fits at ε = 0.4.*

What the table says:

- **Raw echoes.** Both D3 fields are above every other field tried on
  this surface; the highest of those, a D2a field whose n̂ was made with a
  cortex mask, has 0.918 for echo 3. For echo 1 the rise is by
  construction, because the fit uses it.
- **Trend removed.** This takes out the slow fall of the signal with
  depth. Here D3 is not better than D2a-wO. The two ways of averaging
  the bins do not order the fields in the same way.
- **The band.** The fit makes the edge even at the price of the band.
  Whether the band should lie at a constant τ or at a constant fraction
  of the thickness is not answered by these data, so the table gives
  both. The fraction uses the entry into the white-matter label as the
  bottom, and its steps are 1/60.
- **n̂.** D2a-wO was fitted to n̂, so its small angle is by construction.
  D3's levels are further from n̂ than either start's.

### Echo 3 by depth

Per band of the fit's levels, on the columns of the fit:

| levels | D0, no warp | D0, after the fit | D2a-wO, after the fit |
|---|---|---|---|
| 0.08–0.8 | 0.330 | 0.341 | 0.404 |
| 0.8–1.6 (the band) | 0.801 | 0.797 | 0.802 |
| 1.6–2.4 | 0.039 | 0.031 | 0.033 |
| 2.4–3.2 (the edge) | 0.219 | 0.463 | 0.417 |
| 3.2–4.0 | 0.084 | 0.067 | 0.003 |
| all | 0.898 | 0.925 | 0.927 |

The same split for D2a-wO with no warp was not computed.

### Columns left out

A random fifth of the columns (2,327) was taken out of every pair. These
columns get their correction only from their neighbours, through the
smoothness.

| start | no warp | left out of the fit | in the fit |
|---|---|---|---|
| D0 | 0.895 | 0.922 | 0.922 |
| D2a-wO | 0.909 | 0.925 | 0.926 |

The correction at a column can be predicted from its neighbours. The
left-out columns are mixed among the others, so this is a test over a
short distance, not over a gap.

### The two starts

Medians, with the 90th percentile in brackets:

| D0's side against D2a-wO's side | start fields | after one pass |
|---|---|---|
| angle between the gradients | 4.8° (10.1°) | 2.8° (9.0°) |
| distance between the columns at u = 1, mm | 0.10 (0.16) | 0.06 (0.10) |
| at u = 2 | 0.22 (0.34) | 0.18 (0.30) |
| at u = 3 | 0.39 (0.53) | 0.28 (0.45) |
| at the edge | 0.24 (0.43) | 0.13 (0.34) |

The typical distance gets smaller. The large differences remain: the
90th percentile of the angle hardly changes, and at u = 3 the median
distance is still more than one voxel (0.16 mm).

### Laminar images

![D0](figures/column-fit-patch/laminar-D0.png)

![D3-D0, one pass](figures/column-fit-patch/laminar-D3-D0.png)

*Top: en-face images at fixed coordinates, each scaled by itself. Below:
sections. Orange: the entry into the label. Cyan: the contrast edge. In
D0, the en-face images at 2.5 and 2.75 mm show a dark strip where the
cortex is thin and the image is already in the white matter. After one
pass that strip is gone, and the edge is nearly level in the sections.
The streaks on the right at depth are in both.*

![D2a-wO](figures/column-fit-patch/laminar-D2a-wO.png)

![D3-wO, one pass](figures/column-fit-patch/laminar-D3-wO.png)

## The direction of the columns

The angle between a column and the normal of the edge where it arrives.
The plane is fitted to the edge points of the columns within 1.0 mm in 3D.
p5 / p50 / p95 in degrees:

| | D0 | D2a-wO | D3-D0 |
|---|---|---|---|
| disc | 4.1 / 11.8 / 32.8 | 1.7 / 8.2 / 22.9 | 1.8 / 7.8 / 36.9 |
| bottom of the sulcus | 2.5 / 7.0 / 17.8 | 1.2 / 5.7 / 18.3 | 1.5 / 6.4 / 22.3 |

- On the disc, D3-D0's median is lower than D0's (7.8° against 11.8°) and
  equal to D2a-wO's. Its 95th percentile is the highest of the three.
- At the bottom of the sulcus the three medians are within 1.3°.
- The normal is uncertain by more than these differences. The normals
  from the points within 0.5 mm and within 1.0 mm differ by 8.5° (median)
  at the same place.
- By depth, D3-D0's angle to n̂ is lower than D0's from 2.4 to the edge
  (median 7.8° against 10.9°). Nearer the surface it is equal or higher
  (9.1° against 8.6° at 1.6–2.4).

So an improvement of the direction is not shown. D3-wO was not measured
with this plane.

An earlier measure took the neighbours within 0.5 mm on the flat map. It
gave median angles of 14° to 25° at the bottom of the sulcus and 90th
percentiles of 80° to 87° on the disc. Those values are a failure of the
plane: where columns converge, their edge points lie nearly on a line
along the column, and the plane contains the column. In D0, 31 % of the
columns had an angle above 60° for that reason. The flat-map values are
not used here.

## How the form of the pass was found

All rows are on D0's columns. "Edge" and "band" are the SD of the level
at the edge and at the band, on the columns of the fit, before the field
is written. For D0 with no warp they are 0.325 and 0.102, and echo 3's EV
is 0.898 (0.895 on the left-out columns). Every fit in the tables
converged.

### Smoothness across the columns (checks F and G)

Without smoothness across the columns, the fit follows the measured
shifts exactly and is as rough as they are. It does not settle, and
repeated passes on the same columns get rougher each time. The smoothness
row was added for this. ε = 0.2:

| μ | reversal columns | change at iteration 8, p95 | echo 3 EV | left-out EV | edge | band |
|---|---|---|---|---|---|---|
| 0 | 2,698 | 0.152 | 0.922 | – | 0.137 | 0.190 |
| 0.1 | 2,891 | 0.145 | 0.923 | 0.922 | 0.136 | 0.190 |
| 1 | 2,013 | 0.073 | 0.925 | 0.924 | 0.132 | 0.187 |
| **10** | 1,443 | 0.015 | 0.925 | 0.922 | 0.138 | 0.178 |
| 100 | 947 | 0.004 | 0.922 | 0.918 | 0.158 | 0.167 |
| 1000 | 328 | 0.002 | 0.910 | 0.907 | 0.200 | 0.152 |

![The correction r by μ](figures/column-fit-patch/mu-maps.png)

*r at the levels 1.2, 2.0 and 2.8 (columns), for μ = 0 to 1000 (rows).*

- The pattern of r at 1.2 and 2.8 is the same at every μ up to 100: it
  comes from the data. The finer part goes as μ rises.
- At μ = 10 the fit settles and the measures are as good as at any μ.
- At 1.6–2.4 depth explains almost nothing of echo 3 at any μ, and the
  map at 2.0 is the least stable one.

**Solver (G).** The line preconditioner converges at μ up to 10 with
ε = 0.2. At μ = 100 and 1000 it reached the limit of 3,000 iterations, so
those fits used a preconditioner built from the prior. Where both
converge they give the same answer. One pass at μ = 10 takes about 140 s
and 2.5 GB.

**Weights from the noise: tested and dropped.** The weight of a shift
compares its gradient energy with a reference. A reference from white
noise instead of the median raised the median weight from
0.4–0.6 to about 0.9 at most depths. At
μ = 10 it gave more reversals (2,349 against 1,443) and the same or a
lower echo 3 EV over all levels (0.923 against 0.925). It was better at
the edge's levels (0.520 against 0.463) and worse near the surface (0.278
against 0.341).

### Stiffness along the column (checks H2 and I)

| ε | μ | reversal columns | echo 3 EV | EV at 0.8–1.6 | EV at 2.4–3.2 | left-out EV | edge | band |
|---|---|---|---|---|---|---|---|---|
| 0.05 | 10 | 5,490 | 0.907 | 0.719 | 0.561 | 0.906 | 0.128 | 0.198 |
| 0.1 | 10 | 3,050 | 0.913 | 0.751 | 0.531 | 0.913 | 0.129 | 0.189 |
| **0.2** | **10** | 1,443 | 0.925 | 0.797 | 0.463 | 0.922 | 0.138 | 0.178 |
| 0.4 | 10 | 236 | 0.928 | 0.819 | 0.374 | 0.921 | 0.171 | 0.175 |
| 0.8 | 10 | 29 | 0.924 | 0.827 | 0.333 | 0.916 | 0.207 | 0.165 |
| 0.05 | 100 | 4,805 | 0.910 | 0.712 | 0.544 | 0.909 | 0.154 | 0.187 |
| 0.05 | 1000 | 4,130 | 0.900 | 0.719 | 0.415 | 0.887 | 0.207 | 0.171 |
| 0.1 | 100 | 2,850 | 0.915 | 0.744 | 0.513 | 0.906 | 0.152 | 0.178 |

![The shift of the edge and of the band](figures/column-fit-patch/eps-maps.png)

*How far the fit moves the edge (left) and the band (right). Rows: ε =
0.05, 0.2, 0.8 at μ = 10; then ε = 0.05 with μ = 100 and 1000; then
ε = 0.1 with μ = 100.*

- ε is a trade. A soft column flattens the edge more and lets noise in at
  the depths of the band. A stiff column keeps the band's depths clean
  and leaves the edge less flat.
- A stiff column moves the band with the edge. The slope of the band's
  shift against the edge's shift is 0.10 at ε = 0.05, 0.19 at 0.2 and
  0.43 at 0.8.
- No ε gives a band as even as D0's.
- More smoothness across the columns does not replace the stiffness (the
  last three rows).
- The edge is not what harms the band. With the features near and below
  the edge taken out, the band's SD was 0.332 and the EV at 0.8–1.6 was
  0.679: worse, not better.
- The band's larger spread is not an effect of echo 3 or of the way it is
  found. Located in echo 1, 2 or 3, and found again after the warp, its
  SD rises in every fit.

ε = 0.4 is close to 0.2 on most measures. It has a higher EV at the band's
depths, far fewer reversals and a less even edge. The choice of 0.2 gives
weight to the edge; the data do not force it.

### Writing the result back as a field (checks J and K)

The first way spread each correction to the 8 nearest voxels and left all
others empty. The second way also smooths (σ = 1 voxel) and fills the
rest of the domain smoothly.

| D3-D0 | first | second |
|---|---|---|
| voxels with a value | about 130,000 | 2,701,872 |
| columns that stop where the field ends | 4,965 | 0 |
| columns that do not reach the white-matter label | 1,056 | 0 |
| angle of ∇τ to n̂, median | 8.1° | 5.3° |
| angle of ∇τ to D0's, median | 9.5° | 6.5° |
| \|∇τ\|, p95 | 1.93 | 1.81 |
| folds | 69 | 93 |
| \|δ written − δ at the sample\|, median / p95 | 0.011 / 0.056 | 0.023 / 0.095 |

The first field cannot be used to trace columns. The second can. It costs
accuracy at the samples and has some more folds.

## Rounds: tested, and worse after the first (check L)

A round traces new columns in the result, fits them, and writes the
field again. Four rounds were run from each start. D0 / D2a-wO:

| | start | round 1 | round 2 | round 3 | round 4 |
|---|---|---|---|---|---|
| echo 3 EV after the fit, on that round's columns | – | 0.925 / 0.927 | 0.874 / 0.887 | 0.844 / 0.862 | 0.791 / 0.816 |
| left-out columns: no warp | – | 0.895 / 0.909 | 0.905 / 0.906 | 0.873 / 0.884 | 0.811 / 0.835 |
| left-out columns: left out of the fit | – | 0.922 / 0.925 | 0.880 / 0.892 | 0.849 / 0.869 | 0.787 / 0.816 |
| echo 3 EV in the written field, trend removed | 0.710 / 0.737 | 0.719 / 0.699 | 0.696 / 0.699 | 0.683 / 0.677 | 0.659 / 0.673 |
| the same, raw | 0.906 / 0.914 | 0.928 / 0.929 | 0.928 / 0.930 | 0.925 / 0.927 | 0.927 / 0.928 |
| folds | 0 / 0 | 93 / 115 | 152 / 165 | 190 / 206 | 304 / 278 |
| columns that are not monotone | 0 / 0 | 0 / 0 | 10 / 18 | 96 / 212 | 974 / 777 |
| \|∇τ\|, p95 | 1.01 / 1.10 | 1.81 / 1.64 | 2.25 / 2.01 | 2.54 / 2.28 | 2.78 / 2.49 |
| angle of ∇τ to n̂, median | 4.2° / 2.3° | 5.3° / 5.0° | 7.0° / 6.8° | 8.1° / 8.0° | 9.2° / 9.0° |
| SD at the edge | 0.325 / 0.206 | 0.154 / 0.149 | 0.150 / 0.152 | 0.145 / 0.145 | 0.149 / 0.224 |
| SD at the band | 0.102 / 0.081 | 0.158 / 0.129 | 0.167 / 0.151 | 0.184 / 0.175 | 0.210 / 0.183 |

![The rounds](figures/column-fit-patch/rounds-curves.png)

![The section of echo 3 at rounds 1 and 4](figures/column-fit-patch/sections-rounds.png)

![D3-D0 after four rounds](figures/column-fit-patch/laminar-D3-D0-round4.png)

- From round 2 on, the fit lowers echo 3's EV on the left-out columns
  instead of raising it.
- Folds, columns that are not monotone, the spread of |∇τ| and the band's
  SD grow at every round. The edge hardly gets flatter after round 1.
- The steps mostly get smaller from round to round, but not toward a good
  field.
- The raw EV of echo 3 in the written field stays nearly the same. That measure
  alone does not show the damage.
- The two starts do not come much closer: the median distance at u = 3 is
  0.28, 0.25, 0.23 and 0.23 mm after rounds 1 to 4, and at the edge it
  rises from 0.12 to 0.23 mm at round 4.

## Other checks

- **A known warp.** A known smooth warp of ± 0.3 was put on the real
  columns. The fit found it to a median SD of 0.024 over the levels; with
  no fit it is 0.18. It is worse below the edge (0.08 to 0.13 at levels
  3.6 to 4.0). This check was run before the smoothness row was added.
- **A second pass on the same columns** is not near zero. At μ = 10 its
  median |r| is 0.020 at 0.8–1.6 (first pass 0.093), 0.052 at 1.6–2.4
  (0.108) and 0.182 at 3.2–4 (0.284). One pass leaves something undone.
- **Another shift estimator** (`dynamic_shifts`) gave nearly the same
  horizons: the median difference is at most 0.008 down to level 3.2. This
  was also before the smoothness row.

## Results by role and estimator

A failed estimator does not say that the principle has failed.

| role | principle | estimator | result |
|---|---|---|---|
| τ along a column | the same contrast has the same τ | column fit, one pass | works at the edge; no gain at the band |
| noise control across columns | the correction is smooth along the layers | μ row, second order | works at μ = 10 |
| noise control along a column | the correction changes slowly with depth | one stiffness ε | works, but it ties the band to the edge |
| weight of a shift | trust shifts where there is contrast | reference from the median | used |
| | | reference from white noise | dropped: more reversals, no overall gain |
| from columns to a field | the correction is a smooth field | trilinear spread alone | failed: holes and a rough gradient |
| | | spread, smoothing and fill | works; median error 0.02 |
| direction of the columns | columns are the gradient lines of a τ that fits the contrast | tracing in the result of one pass | no improvement shown |
| | | four rounds of trace, fit and write | failed: the field gets worse |

The rounds fail as an iteration of this fit with this write-back. That
does not test whether columns should follow the gradient of τ.

## Conclusion

One pass of the column fit, with ε = 0.2, μ = 10 and the second
write-back, is the best τ result on the patch among the fields tried in
work items 3 and 4, judged by the raw echoes. It makes the grey-to-white
edge nearly level. The gain holds on the held-out echo and on left-out
columns.

It is not better in everything. It explains echo 3 no better at the depths
of the dark band, makes the band less even in τ, has about 100 folded
voxels where the start fields have none, and moves the levels away from
n̂. The direction of the columns is not shown to improve. A second round
does not repair any of this; it makes the field worse.

## Limits

- One patch, one surface, one specimen. No other patch was tried.
- The values of ε and μ were chosen on the patch where they are judged,
  and echo 3 was among the measures that were read for the choice. Echo 3
  is held out of the fit, not of the choice.
- No noise floor. The planned fits on echo 1 alone and on echo 2 alone
  were not run, so a small difference between two D3 fields cannot be
  called real.
- The edge is searched near the white-matter label, and the band's
  fraction uses that label. The label is in these measures, not in the
  fit.
- The coordinates of the fields other than D0 are not in mm, and each fit
  names its levels by its own mean. Their SDs are close to mm, not equal
  to it (median |∇τ| is 0.97 to 1.08).
- The direction rests on the layers alone. The vessel count and marks by
  the user were not made.
- The angles with the 3D plane are from a separate analysis whose code is
  not tracked.
