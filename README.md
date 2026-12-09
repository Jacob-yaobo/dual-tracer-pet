# dual-tracer-pet

Lesion-level analysis of paired PSMA and [¹⁸F]FDG PET/CT examinations.

`dualtracer` takes a PSMA and an FDG PET/CT of the same patient and

1. segments lesions on each PET image (your own model or existing masks),
2. splits each segmentation into individual lesions,
3. registers the FDG CT to the PSMA CT (whole body),
4. matches PSMA and FDG lesions and labels each lesion as **concordant**
   (PSMA⁺/FDG⁺), **PSMA-only** or **FDG-only**,
5. assigns lesions to organs (bone, lymph node, liver, lung) with TotalSegmentator,
6. computes lesion- and patient-level PET parameters (MTV, SUVmax, SUVmean,
   TLP/TLG) for whole-body, concordant and single-tracer disease.

Manual review can be added after steps 2, 4 and 5. The `analysis/` folder holds
survival analysis scripts that use the resulting patient table.

The repository contains no patient data and no trained segmentation models.

```text
PSMA PET/CT ─► segmentation ─► lesion partition ─┐
                                                 ├─► lesion matching ─► organ assignment ─► PET parameters
FDG PET/CT  ─► segmentation ─► lesion partition ─┤
FDG CT ──────────► registration to PSMA CT ──────┘
```

How each step works, with all parameters, is described in
[docs/method.md](docs/method.md).

## Installation

```bash
git clone https://github.com/Jacob-yaobo/dual-tracer-pet.git
cd dual-tracer-pet
pip install -e ".[all]"
```

Python ≥ 3.10. Optional extras can be installed separately:

| Extra | Needed for | Package |
| --- | --- | --- |
| `registration` | `register` | `antspyx` |
| `anatomy` | `assign-organs` | `TotalSegmentator` 2.7.0 |
| `segmentation` | `segment` with nnU-Net | `nnunetv2` |
| `analysis` | `analysis/` scripts | `lifelines`, `scikit-survival`, … |
| `test` | `pytest` | `pytest` |

## Quick start with synthetic data

```bash
python examples/make_synthetic_images.py --out demo
dualtracer segment            --input demo/images --output demo/out --masks demo/masks
dualtracer partition          --input demo/images --output demo/out
dualtracer partition-reviewed --input demo/images --output demo/out
dualtracer register           --input demo/images --output demo/out
dualtracer match              --input demo/images --output demo/out
dualtracer features           --input demo/images --output demo/out
dualtracer collect            --input demo/images --output demo/out
```

This creates three small cases whose FDG examination is shifted relative to the
PSMA examination and writes `demo/out/cohort_patient_features.csv`.
Organ assignment is skipped here because TotalSegmentator needs real CT images.

## Input

```text
<input>/<case_id>/psma/pet.nii.gz   PSMA PET in body-weight SUV
<input>/<case_id>/psma/ct.nii.gz    CT of the PSMA PET/CT
<input>/<case_id>/fdg/pet.nii.gz    FDG PET in body-weight SUV
<input>/<case_id>/fdg/ct.nii.gz     CT of the FDG PET/CT
```

`dualtracer.io.suv_body_weight` converts activity concentration (Bq/mL) to SUV.

## Usage

Every step reads the output of the previous step from `<output>/<case_id>/`.
`--cases` restricts a step to selected cases, `--config` points to your own copy of
[`dualtracer/default_config.yaml`](dualtracer/default_config.yaml).
`dualtracer run` executes all steps in one go without review.

### 1. Segmentation

With nnU-Net v2 models (set `segmentation.psma_dataset` and
`segmentation.fdg_dataset` in your configuration and `nnUNet_results` in the
environment):

```bash
dualtracer segment --input data --output out --config my_config.yaml
```

With existing masks stored as `<masks>/<case_id>/<tracer>/mask.nii.gz`:

```bash
dualtracer segment --input data --output out --masks masks
```

Other methods can be connected by implementing `dualtracer.segmentation.Segmenter`.

### 2. Lesion partition and review

```bash
dualtracer partition --input data --output out
```

To review, open `out/<case_id>/review/<tracer>_mask_for_review.nii.gz` together
with the PET, delete false-positive lesions and draw missed ones, and save the
result as `<tracer>_mask_reviewed.nii.gz` in the same folder. Then:

```bash
dualtracer partition-reviewed --input data --output out
```

Cases without a reviewed mask keep the automated result.

### 3–4. Registration, matching and review

```bash
dualtracer register --input data --output out
dualtracer match    --input data --output out
```

`out/<case_id>/review/matches_reviewed.csv` lists every proposed match with
`accepted = 1`. Set `accepted = 0` to reject a match, or add a row
(`psma_id`, `fdg_id`, `accepted = 1`) for a missed one. Lesion ids refer to
`psma/lesion_labels.nii.gz` and `fdg/lesion_labels.nii.gz`;
`registration/fdg_labels_in_psma.nii.gz` shows the FDG lesions on the PSMA grid.

### 5. Organ assignment and review

```bash
dualtracer assign-organs --input data --output out
```

Fill in or correct the `organ` column of
`out/<case_id>/review/<tracer>_organs_reviewed.csv`
(`bone`, `lymph_node`, `liver`, `lung` or any other site name).

### 6. PET parameters

```bash
dualtracer features --input data --output out
dualtracer collect  --input data --output out
```

## Output

```text
out/<case_id>/
├── psma/, fdg/        lesion label maps, lesions.csv, organs_auto.csv
├── registration/      transforms, fdg_ct_in_psma.nii.gz, fdg_labels_in_psma.nii.gz
├── matching/          matches_auto.csv, phenotypes.csv
├── review/            files to review and corrections.json
└── features/          lesion_features.csv, patient_features.csv
out/cohort_patient_features.csv   one row per patient
out/cohort_lesion_features.csv    one row per lesion
out/cohort_corrections.csv        number of manual corrections per case
```

### Patient-level parameters

Column names follow `<tracer>_<set>_<measure>`, for example `fdg_concordant_mtv`.

| Tracer | Lesion sets | Measures |
| --- | --- | --- |
| `psma` | `total`, `concordant`, `only` | `mtv`, `suvmax`, `suvmean`, `tlp` |
| `fdg` | `total`, `concordant`, `only` | `mtv`, `suvmax`, `suvmean`, `tlg` |

`total` is the whole-body lesion mask of that tracer, `concordant` the part of it
that belongs to concordant lesions and `only` the single-tracer lesions.
MTV is in mL, TLP and TLG are MTV × SUVmean. A set without lesions has all
measures equal to 0. Organ-level columns (`<tracer>_<organ>_<measure>`), lesion
counts per phenotype, `mismatch` (at least one FDG-only lesion) and
`visceral_metastasis` (any liver or lung lesion) are added as well.

## Statistical analysis

See [analysis/README.md](analysis/README.md). `examples/make_synthetic_cohort.py`
creates example input tables.

## Tests

```bash
pip install -e ".[test]"
pytest
```

## Citation

If you use this code, please cite the accompanying publication (reference will
be added after publication).

## License

MIT, see [LICENSE](LICENSE).
