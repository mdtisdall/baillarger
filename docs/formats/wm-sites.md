# wm-sites: the places of the white surface to review

SpecVersion `wm-sites/1`. Written by
`python -m baillarger.wm_sites SURF [--out DIR] [--random-share S] [--random-seed N]`
(`baillarger.wm_sites.write_sites`) from a white surface (`white-surf/1`), its
corrected segmentation and its fixes (`wm-dseg/1`); read by
`baillarger.wm_sites.read_sites`. The sidecar's keys are enforced by
`baillarger.wm_sites.SITES_SPEC`, and `tests/test_bids.py` checks that the table
below lists the same keys, types and requirements.

The sites are the review queue of the WM mask, one file per hemisphere: a
reviewer looks at each in turn and records an answer (`wm-edits/1`). The
review pane reads them with `baillarger.wm_sites.read_sites`. Nothing else
reads them.

## Site kinds

| Kind | From |
|---|---|
| `override` | A fix that changes edited voxels (the fix table's `overrides` is not `n/a`, `wm-dseg-fixes/1`) |
| `contact-handle` | A wall that closes a handle of the WM mask at the contact with the cortex (The contact's sites) |
| `contact-piece` | A piece of the contact besides the largest |
| `contact-border` | A border loop of the largest piece of the contact |
| `misfacing` | Misfacing faces of the surface (below) |
| `crease` | Crease edges of the surface (Creases) that no misfacing site takes |
| `handle-fix` | A handle fix (`handle_cut` or `handle_fill`) with a wall of `MinWallVoxels` or more, that is not an override |
| `random` | A random vertex of the surface (Random sites) |

To accept the fix of an override site, the user writes the fix's labels
into the label edits (`label-edits/1`). Then the edited voxels have the
fix's labels, the next `dseg` run does not change them, and the fix is not
an override there. In the viewer's review pane, the choice `accept-fix` of an
override site does this write (`wm-edits/1`). The answer log (`wm-edits/1`)
is not read.

At a `contact-handle` site, the choice `apply-wall` writes the wall's labels
into the label edits: the WM label for a fill, and the label of the nearest
voxel outside the mask for a cut. The reviewer can also pick another choice,
paint, or answer `leave`.

A site with creases (a `crease` site, or a `misfacing` site that took
creases) proposes a choice (`proposal`, `wm-choices`): `remove-strand` or
`fill-gap`. To accept it, the reviewer picks that choice at the site: the
review pane previews it, as any choice, and writes its labels into the label
edits. The reviewer can also pick another choice, paint, or answer `leave`
(the crease stays).

Without a fix table next to the corrected segmentation (an output older
than `wm-dseg-fixes/1` with its table), the file has no override and no
handle-fix sites.

## Files

Next to the white surface, in `DERIV/sub-<sub>/ses-<ses>/anat/`, or in `DIR`
if given, hemisphere `<h>`:

| File | Content |
|---|---|
| `sub-<sub>_ses-<ses>_hemi-<h>_desc-wmsites_sites.tsv` | One row per site, in queue order |
| `sub-<sub>_ses-<ses>_hemi-<h>_desc-wmsites_sites.json` | Sidecar, `wm-sites/1` |
| `sub-<sub>_ses-<ses>_hemi-<h>_desc-wmsites_walls.npy` | The voxels of the walls of the contact-handle sites: 12-byte records, `index` (int64, the voxel's linear index in C order of the segmentation's grid) and `site` (int32, the site's `rank`). Empty with no such site |

The `sites` suffix is ours (BIDS has none for this), in BIDS's entity order.

## Sites

A face of the white surface is misfacing when its normal points away from (or
square to) the sum of its three corners' normals, each corner's normal being
the sum of its faces' cross products. The surface is one level set of a
field, so no face is flipped against the field; a misfacing face marks a place
where the surface folds back within a few faces: a pinch, the tip of a thin
strand, the stub of a handle cut. Faces whose centroids are within
`GroupVoxels` of each other (single linkage) are one site; its centre is the
voxel nearest the mean of its faces' centroids.

## Creases

A crease is an edge of the white surface whose two faces are folded back on
each other: the cosine of the angle between their normals (in mm) is at
most `CreaseCosine` (−0.9, 154.16°). It is the shared test of
`baillarger.mesh_checks` (`edge_folds`). The surface stays embedded at a
crease, but its normals are not well defined there.

The tip of a crease is a voxel: of the two vertices opposite the crease
edge, take the one nearer to an end of its own grid edge (its edge key,
`white-surf/1`); the tip is that end. On the first hemisphere (INDD121850,
R; 162 creases), both opposite vertices lay within 0.35 voxel of a voxel
centre, at one voxel or at two neighbouring voxels on the same side of the
mask: the end of a WM strand one voxel thick (about three quarters) or of a
gap one voxel wide (the rest).

Creases whose edge midpoints are within `GroupVoxels` of each other (single
linkage) are one group. A group with a midpoint within `GroupVoxels` of the
centroid of a misfacing face joins that face's site. Every other group is a
`crease` site, centred on the tip of its crease with the largest angle.

The proposal of a site with creases comes from the tip of its crease with
the largest angle: `remove-strand` if the tip is in the WM mask, `fill-gap`
if not. The choice acts at the site's centre voxel; for a `misfacing` site
that is not the tip, and the preview shows whether it reaches the tip. On
the first hemisphere, 48 of the 57 proposals changed the tip voxel when run
at the site's centre.

## The contact's sites

The contact is the part of the white surface between the WM mask and the cortex
label (`white-surf/1`). On a segmentation without the topology correction
(`wm-dseg/1`, `Corrected` false) it has the abnormalities of the labels, and
each is a site (`baillarger.contact_sites`). Nothing changes a label here. A
corrected segmentation has no such sites.

**Handles.** `baillarger.handles.remove_handles` runs on the mask, and its moves
are not applied. Each move is a wall: a set of voxels that takes a handle out of
the mask if they all become WM (`fill`) or all stop being WM (`cut`). Most
handles of the mask are not handles of the contact: a tunnel of outside medium
gives the contact a hole. The rim of a wall is the wall's voxels next to the mask
for a fill, and the voxels outside the mask next to the wall for a cut. A wall
with only the cortex label on its rim is a site. The walls of the sites are then
applied to a copy of the labels, and the handles of the new contact are counted.
If some are left, the walls with part of their rim in the cortex are added in
order, the largest part first, and those at which the count falls are sites.
Not every such wall takes a handle out of the contact: some close a small hole in
it. The table does not say which. `ContactHandlesLeft` is the count with the walls of all the sites applied: a
number above 0 says that the contact has handles with no site.

**Pieces.** Each connected piece of the contact, besides the one with the
largest area, is a site. Pieces that touch at a single vertex are not joined.

**Border loops.** Each loop of the largest piece's border is a site. The long
ones are the real edge of the cortex; a short one is a hole.

The site of a handle is the voxel of its wall nearest the wall's mean. The site
of a piece or a loop is its vertex nearest the mean of its vertices, rounded to
the nearest voxel. A voxel names its site in the
answer log (`wm-edits/1`), so a contact site whose voxel another site has takes
the nearest voxel that no site has.

## Excisions

The cut faces of a specimen are ragged, so most of the sites can be at them. On
the first hemisphere (INDD121850, R, without the topology correction and with no
label edits), 977 of the 1,193 sites were, but only about 6% of the contact.

If the input labels (the first source of the segmentation) are an excised aseg
(`desc-excised_dseg`) with the excision map of the same run next to it
(`desc-excisions_mask`, `wm-excisions/1`), each site has the number of excised
voxels near it (`excised`). The sites with one or more are last in the queue.
None is left out. An override site keeps its place, because it is about the
user's own edits. A map of another run than the labels is an error.

With no map, the queue does not say which sites are at a cut face. Only an aseg
that gives excisions a tissue label has a map.

## The table

Tab-separated, with a header row, one row per site, in queue order: the
override sites (by fix id), then the contact's sites (the handles, the pieces,
the border loops), then the misfacing sites (in their order,
below), then the crease sites (in their order, below), then the handle-fix
sites (larger walls first; ties: by fix id). With an excision map, the sites at
an excision come after all of these, in the same order (Excisions). The random
sites are among the others (Random sites). An empty value is `n/a`.

| Column | Type | Meaning |
|---|---|---|
| `rank` | integer | Place in the queue, from 1. 0 means no rank (a random site); the ranked sites are numbered without the random ones |
| `kind` | string | A kind of Site kinds |
| `i`, `j`, `k` | integer | The site's centre voxel (0-based) on the segmentation's grid |
| `faces` | integer | Its misfacing faces (0 for the other kinds) |
| `tissue` | string | The labels outside the WM mask within `TissueVoxels` (a cube): `grey matter` (cortex: 3 or 42), `fluid` (outside, 0; or a label of `baillarger.labels.TO_OUTSIDE`: 24, 4, 5, 31, 43, 44, 63, which `wm-dseg/1` sets to 0 and only a dseg written before that rule holds; ex vivo they hold outside medium), `mixed` (both) or `other` |
| `cut`, `fill`, `cavity` | integer | Voxels of each kind of topology fix (`desc-wmtopofixes` codes 1, 2, 3) within `FixVoxels` (a cube) |
| `wm_face_pieces`, `wm_any_pieces` | integer | Pieces of the WM mask within `ContactVoxels` (a cube), with face adjacency and with any adjacency: more with face adjacency means pieces that touch only at an edge or a corner |
| `gap_face_pieces`, `gap_any_pieces` | integer | The same for the voxels outside the mask |
| `wm_thickness` | number | The largest distance (voxels) from a WM voxel to the nearest voxel outside the mask, within `CoreVoxels` (a cube); 1 for a strand one voxel wide |
| `gap_width` | number | The same outside the mask; 1 for a gap one voxel wide |
| `fix` | integer | The fix's id in the fix table, for `override` and `handle-fix`; 0 for the other kinds |
| `wall` | integer | The fix's wall (the fix table's `wall`), or the voxels of a `contact-handle` site's wall; 0 if none |
| `creases` | integer | The crease edges of the site; 0 for `override`, `handle-fix` and `random` |
| `crease_angle` | number or `n/a` | The largest angle (degrees, 1 decimal) between the normals of a crease's two faces; `n/a` with no crease |
| `proposal` | string or `n/a` | The proposed choice: `remove-strand` or `fill-gap` (Creases); `n/a` with no crease |
| `move` | string or `n/a` | `contact-handle`: what closes the mask's handle, `fill` (the wall becomes WM) or `cut` (the wall stops being WM) |
| `length_mm` | number or `n/a` | `contact-piece`, `contact-border`: the length of the border (mm, 3 decimals) |
| `area_mm2` | number or `n/a` | `contact-piece`: the area (mm², 3 decimals) |
| `beyond` | string or `n/a` | `contact-piece`, `contact-border`: the labels on the other side of the border, the commonest first, with commas: the labels outside the mask at the triangles next to it. `n/a` for a closed piece, which has no border |
| `excised` | integer or `n/a` | The excised voxels within `ExcisionVoxels` (a cube) of the centre voxel (Excisions); `n/a` with no excision map |

A table written before the last column, or before the last five, does not have
them; `baillarger.wm_sites.read_sites` gives them as `n/a`.

For a fix site, the centre voxel is the fix table's `i`, `j`, `k`. For a
crease site, it is the tip; its measures are taken there.

The order of the contact's sites: the handles, fills before cuts, then fewer
voxels first; the pieces, the largest first; the border loops, the shortest
first. The order is the only use of size and length: no site is left out.

The order of the misfacing sites: by `tissue` (grey matter, mixed, fluid,
other), then more faces first, then more fixes, then by the centre voxel.
The order of the crease sites: by `tissue`, then more creases first, then
the larger `crease_angle` first, then by the centre voxel.

## Random sites

Random sites are a sample of the surface, to compare with the ranked sites: an
error at a random site that no ranked site is near is one that the detectors
miss. They are in the table only if the command is given a random share S
(`--random-share`, 0 to below 1; the default is 0). With N ranked sites, the
table has n = round(N S / (1 - S)) random sites, so S is their share of the rows.

The draw: `baillarger.wm_sites.random_sites` takes the vertex numbers

    np.random.default_rng(seed).choice(len(v_vox), size=n, replace=False)

where `v_vox` holds the vertices of the white surface in voxels of the
segmentation's grid and `seed` is `--random-seed` (default 0). Each vertex has the same weight. The `n` vertices are
different. `n` more than the number of vertices is an error. `n` = 0 gives no
sites.

The site of a vertex is its position rounded to the nearest voxel (`np.rint`),
then clipped into the grid. The row has the same columns as a ranked row. The
measures are those of a ranked site, taken at that voxel. `kind` is `random`,
`rank` is 0, `faces` and `creases` are 0, and `crease_angle` and `proposal`
are `n/a`. A random site at the voxel of another site is left out.

The places of the random sites among the n + N rows are the first n of
`np.random.default_rng(seed).permutation(n + N)` (`baillarger.wm_sites.mix`),
in the order of the draw. The ranked sites keep their order.

The review pane does not say that a site is random until it is answered.

## Sidecar keys: wm-sites/1

| Key | Type | Required | Meaning |
|---|---|---|---|
| `SpecVersion` | string | yes | `wm-sites/1` |
| `Description` | string | yes | What the files are |
| `Sources` | array of strings | yes | The white surface's `.surf.gii` and `.dat`, the corrected segmentation and its fixes image, then (if there) the fix table and the excision map (absolute paths) |
| `SourcesSHA256` | object | yes | SHA-256 of each source, by path (the segmentation's is the `DecidedAgainst` of answers decided on these sites) |
| `Provenance` | object | yes | `Created` (ISO 8601), `Function`, `Version` (baillarger), `Commit`, `Dirty` |
| `Hemisphere` | string | yes | `R` or `L` |
| `FilledLabels` | array of integers | yes | The labels of the WM mask |
| `MisfacingFaces` | integer | yes | Misfacing faces of the surface |
| `CreaseEdges` | integer | yes | Crease edges of the surface |
| `CreaseCosine` | number | yes | The crease test's cut-off: the cosine of the angle between the two normals at or below which an edge is a crease (`baillarger.mesh_checks.FOLD_COS`) |
| `Sites` | integer | yes | Rows of the table |
| `GroupVoxels` | number | yes | Faces whose centroids are this close are one site; also the grouping of creases, and how near a misfacing face a crease group joins its site |
| `FixVoxels` | integer | yes | Half-side of the cube in which fixes are counted |
| `TissueVoxels` | integer | yes | Half-side of the cube that names the tissue |
| `ContactVoxels` | integer | yes | Half-side of the cube in which pieces are counted |
| `CoreVoxels` | integer | yes | Half-side of the cube in which thickness and gap are read |
| `MinWallVoxels` | integer | yes | The smallest wall of a `handle-fix` site |
| `SitesByKind` | object | yes | Rows of the table, by kind |
| `RandomShare` | number | no | The share of random sites asked for. Not there with no random sites |
| `RandomSeed` | integer | no | The seed of the random sites. Not there with no random sites |
| `ExcisionVoxels` | integer | no | Half-side of the cube in which excised voxels are counted. Not there with no excision map |
| `ExcisionSites` | integer | no | Rows of the table with `excised` above 0. Not there with no excision map |
| `WallsFile` | string | no | The name of the walls' file, next to the table |
| `ContactHandles` | integer | no | The handles of the contact, all pieces together. Not there for a corrected segmentation |
| `ContactHandlesLeft` | integer | no | The handles of the contact when the walls of all the `contact-handle` sites are applied. Not there for a corrected segmentation |
