# Method

This page explains how each step of the pipeline works and which parameters
control it. All parameters are set in `dualtracer/default_config.yaml` and can be
overridden with `--config`.

## 1. Segmentation

Lesions are segmented on each PET image separately, with one model per tracer.
The package calls nnU-Net v2 (`nnUNetv2_predict`) with PET in body-weight SUV as
the only input channel, the `3d_fullres` configuration, the model trained on the
full training set (fold `all`) and no test-time augmentation. Trained models are
not distributed with the package; you can train your own, use existing masks, or
connect another method through `dualtracer.segmentation.Segmenter`.

## 2. Lesion partition

A lesion is a 26-connected component of the binary segmentation mask. No uptake
threshold is applied. Connected components of the automated segmentation with a
volume below 0.1 mL are removed (`lesions.min_volume_ml`). Components of the
reviewed mask are not filtered by default (`lesions.min_volume_ml_reviewed`), so
lesions added during review are always kept.

**Review.** The automated mask is written for review. Readers delete
false-positive findings (for example physiological uptake) and add missed
lesions; lesion boundaries are not edited. The reviewed mask defines the final
lesions. Review of the segmentation takes place before lesion matching.

## 3. Registration

The FDG PET/CT is registered to the PSMA PET/CT using the two CT images: the PSMA
CT is the fixed image and the FDG CT the moving image. Registration uses ANTs
(ANTsPy) with three stages, all with Mattes mutual information (32 bins):

| Stage | Iterations per level | Shrink factors | Smoothing (voxels) |
| --- | --- | --- | --- |
| Rigid | 1000 × 500 × 250 × 100 | 8 × 4 × 2 × 1 | 3 × 2 × 1 × 0 |
| Affine | 1000 × 500 × 250 × 100 | 8 × 4 × 2 × 1 | 3 × 2 × 1 × 0 |
| SyN (gradient step 0.2, update field σ 3, total field σ 0) | 100 × 70 × 50 × 20 | 8 × 4 × 2 × 1 | 3 × 2 × 1 × 0 |

The rigid and affine stages use the `antsRegistrationSyN` settings; the SyN stage
starts from the affine result. The resulting transformation is applied to the
FDG lesion label map with nearest-neighbor interpolation, onto the PSMA PET grid.
PET images are not resampled: registration is only used to determine which
lesions correspond.

## 4. Lesion matching and phenotypes

In the common image space, an FDG lesion and a PSMA lesion are matched when the
number of overlapping voxels exceeds 10% of the voxel count of the smaller of
the two lesions (`matching.overlap_fraction`).

Matches are treated as edges of a graph whose nodes are the PSMA and FDG
lesions. Each connected component of this graph forms one **concordant** lesion
(PSMA⁺/FDG⁺): when a lesion matches more than one lesion of the other tracer, all
of them are merged, including lesions that are connected only through another
match. Lesions without a match are **PSMA-only** or **FDG-only**.

**Review.** The proposed matches are written to a table. Readers reject
incorrect matches, which turns the lesions into single-tracer lesions, and add
missed matches. Phenotypes are assigned from the reviewed table.

## 5. Anatomical assignment

The CT of each examination is segmented with TotalSegmentator 2.7.0 (task
`total`, 117 anatomical structures), and the structure mask is resampled to the
PET grid. A lesion receives a provisional label when more than 50% of its voxels
lie within one structure (`anatomy.min_fraction`). Structures are grouped into
bone, liver and lung (`anatomy.groups`); other structures keep their own name.

**Review.** Readers confirm or correct each provisional label and classify the
lesions without one. Lymph nodes are not segmented by TotalSegmentator, so lymph
node lesions are always labelled during review. The analysis groups are bone,
lymph node, liver and lung.

## 6. PET parameters

All parameters are measured on the PET image of each tracer in its native image
space. For a set of voxels:

* SUVmax: maximum SUV;
* SUVmean: mean SUV;
* MTV: total volume (mL);
* TLG (FDG) or TLP (total lesion PSMA, PSMA): MTV × SUVmean.

Patient-level parameters are measured on three lesion sets per tracer: the
complete reviewed mask (whole body), the concordant lesions and the
single-tracer lesions. Concordant FDG and PSMA parameters are measured on the
FDG and PSMA components of the concordant lesions, respectively. This gives 2
tracers × 3 lesion sets × 4 measures = 24 parameters. An empty lesion set gives
0 for all four measures. Organ-level parameters are measured in the same way on
the lesions of each organ group.

## Review bookkeeping

For every case, `review/corrections.json` records:

* segmentation: automated, deleted, added and final lesions per tracer
  (final = automated − deleted + added);
* matching: proposed and final concordant lesions, proposed concordant lesions
  that were rejected, and final concordant lesions that were added during review
  (counted after merging);
* anatomy: provisional labels, corrected labels and lesions labelled only during
  review.
