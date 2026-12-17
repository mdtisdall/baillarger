# far-cortex: the cortex label far from the WM

SpecVersion `far-cortex/1`. Written by
`python -m baillarger.far_cortex LABELS --out DERIV [--edits EDITS] [--far-mm MM]`
(`baillarger.far_cortex.write_far_cortex`); the table is read by
`baillarger.far_cortex.read_table`. The keys are enforced by
`baillarger.far_cortex.FAR_SPEC`. `tests/test_bids.py` checks that the table
below lists the same keys, types and requirements.

A check of the input labels before the WM steps (`docs/formats/wm-dseg.md`).
Where pathology takes away the contrast between the WM and the cortex, a
segmentation can give the cortex label to whole gyri, with no WM label in
them. These are large errors, and a person corrects them in the editor first,
before the review of the WM surface's sites (`docs/formats/wm-sites.md`).

The check finds the cortex label that is far from any WM label. A fused
sulcus, where two banks of cortex touch, is thick but not far: each bank has
the WM behind it. A thin gyrus with no WM label in its crest is far only near
its tip, so its region is small. The table lists the regions largest first: it
orders the review and does not judge a region.

`LABELS` is the input labels of `python -m baillarger.white_dseg` (for example
the excised aseg, `docs/formats/wm-excisions.md`). `EDITS` is the diff of the
label edits (`docs/formats/label-edits.md`), applied first, so that a run
after the corrections shows what is left. The hemisphere is the one whose WM
label is in `LABELS`.

## Files

In the BIDS derivatives root `DERIV`, for an input with entities `sub` and
`ses`, and the hemisphere `h`:

| File (in `sub-<sub>/ses-<ses>/anat/`) | Content |
|---|---|
| `sub-<sub>_ses-<ses>_hemi-<h>_desc-farcortex_dseg.nii.gz` | The regions: uint16, each voxel of a region holds the region's `index`, 0 elsewhere. The grid and affine of `LABELS` |
| `sub-<sub>_ses-<ses>_hemi-<h>_desc-farcortex_dseg.tsv` | The table (below): one row for each region |
| `sub-<sub>_ses-<ses>_hemi-<h>_desc-farcortex_dseg.json` | Sidecar, `far-cortex/1` |

`DERIV/dataset_description.json` (`DatasetType` `derivative`) is written if
it is not there. BIDS's `hemi` and `desc` entities and its `dseg` suffix are
standard. The `desc` value is ours. The table is the dseg's look-up table
(`index`, `name`) with more columns.

## The regions

1. The cortex voxels have the cortex label (`CortexLabel`). The WM voxels have
   a label of `WMLabels`: the labels that the WM steps fill into the WM mask
   (`baillarger.labels.FILLED_LABELS`).
2. The distance of a cortex voxel is the Euclidean distance (mm, with the
   voxel size of `LABELS`) from its centre to the nearest WM voxel's centre.
   With no WM voxel, it is infinite.
3. The far voxels are the cortex voxels with a distance above `FarMM`
   (default 3.5 mm: a bank of cortex is about 2 to 3 mm thick).
4. The grown voxels are the cortex voxels within `FarMM` (Euclidean, at most)
   of a far voxel. They include the far voxels.
5. A region is a piece of the grown voxels, with 26-connectivity.
6. The regions are numbered from 1 by their voxels, the most first. Ties: the
   smaller flat index (C order) of the region's deepest voxel (below).

## Table

| Column | Type | Meaning |
|---|---|---|
| `index` | integer | The region's number, from 1, in the order of The regions |
| `name` | string | `far-<index>` |
| `voxels` | integer | The region's voxels |
| `volume_mm3` | number | The region's volume, mm³ |
| `far_mm` | number | The largest distance from the WM in the region, mm |
| `i`, `j`, `k` | integer | The region's deepest voxel: the first voxel (C order) with that largest distance (0-based, on the grid of `LABELS`). The place to look first |

## Sidecar keys: far-cortex/1

| Key | Type | Required | Meaning |
|---|---|---|---|
| `SpecVersion` | string | yes | `far-cortex/1` |
| `Description` | string | yes | What the file is |
| `Sources` | array of strings | yes | `LABELS`, then `EDITS` if given (absolute paths) |
| `SourcesSHA256` | object | yes | SHA-256 of each source, by path |
| `Provenance` | object | yes | Created, Function, Version, Commit, Dirty |
| `Hemisphere` | string | yes | `R` or `L` |
| `CortexLabel` | integer | yes | The cortex label |
| `WMLabels` | array of integers | yes | The labels taken as the WM |
| `FarMM` | number | yes | The distance from the WM above which a cortex voxel is far, mm |
| `CortexVoxels` | integer | yes | Voxels with the cortex label (after the edits) |
| `FarVoxels` | integer | yes | The far voxels |
| `Regions` | integer | yes | Rows of the table |
| `RegionVoxels` | integer | yes | Voxels of all the regions |

## In the viewer

`python -m baillarger.viewer ... --far-cortex DSEG` (`DSEG`: the
`desc-farcortex_dseg.nii.gz`, with its table next to it;
`baillarger.viewer.far_regions`) adds a bar to the volume pane: ‹ and ›, or
the list, step through the regions in the table's order. Each step moves the
crosshair to the region's deepest voxel, centres the slices on it and zooms so
that the region's box fills them. "show" puts the regions over the echo (the
label menu's "far cortex": one colour per region, six colours in turn). The
corrections are painted as any other label edit. The viewer reads the map and
the table once: after a new run of the check, start it again.

## Memory and scale

The distance is exact: the separable transform of Felzenszwalb and
Huttenlocher (2012), one axis at a time, in float32, on the bounding box of
the cortex and WM voxels (`baillarger.far_cortex.sq_distance`). The command
needs about 30 bytes a voxel of the grid at its peak: 9.3 GB and 25 s for a
hemisphere at 0.16 mm (308 million voxels) on a laptop. At 50 µm the distance
needs blocks with a halo of `FarMM`.
