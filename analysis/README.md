# Statistical analysis

Survival and response analyses on the patient table produced by
`dualtracer collect`. All analyses are at the patient level. A derivation cohort
is used to choose cutoffs and build the survival tree and the organ-based score;
these are stored in `locked/` and then applied to a validation cohort.

## Input

Configure the paths for each cohort (`derivation`, `validation`) in `config.yaml`:

* `features`: `cohort_patient_features.csv` from `dualtracer collect`;
* `lesions`: `cohort_lesion_features.csv` from `dualtracer collect` (used by `11_cohort_summary.py`);
* `clinical`: one row per patient with `case_id`, the variables listed in
  `clinical_variables`, the end points `pfs_months`, `pfs_event`, `os_months`,
  `os_event` (OS is optional in the validation cohort) and a binary response
  column (default `psa50`: 1, 0 or empty).

To try the scripts without data:

```bash
python examples/make_synthetic_cohort.py --out analysis/data
```

## Scripts

| Script | Content |
| --- | --- |
| `01_univariable.py` | Derivation cohort: each clinical variable and each of the 24 PET parameters is split at the cohort median; Kaplan–Meier with log-rank test and univariable Cox regression for PFS and OS; Benjamini–Hochberg correction across all variables, separately for each end point. Writes the cutoffs to `locked/cutoffs.json`. |
| `02_power.py` | Smallest hazard ratio detectable with the observed number of events (Schoenfeld formula, D = 4(z₁₋α/₂ + z₁₋β)² / (ln HR)², two-sided α = .05, two equal groups, 80% and 90% power). |
| `03_survival_tree.py` | Two-level Kaplan–Meier survival tree: a whole-body parameter at the first level and a lesion-phenotype parameter within each first-level group, each chosen by the smallest log-rank P value at the median. Writes `locked/survival_tree.json`. |
| `04_ops.py` | Organ-based PET score (OPS): bone FDG MTV above the median (2 points), hepatic or pulmonary metastasis (2 points), lymph node FDG MTV above the median (1 point); OPS ≥ 2 is high risk. Writes `locked/ops.json`. |
| `05_validation.py` | Validation cohort: PET parameters with P < .05 for PFS in the derivation cohort are tested with the derivation cutoffs (Benjamini–Hochberg correction across these parameters); the survival tree and the OPS are applied from `locked/`. |
| `06_comparators.py` | Survival tree compared with mismatch (at least one FDG-only lesion), whole-body FDG MTV split at the derivation median and continuous whole-body FDG MTV: HR, log-rank P, Harrell's C-index and ΔC with 95% CIs from 2000 paired bootstrap resamples. |
| `07_random_survival_forest.py` | Random survival forest on the 24 PET parameters: 500 trees, 5-fold cross-validated C-index, permutation importance. |
| `08_review_summary.py` | How often the segmentation and the lesion matching were corrected during review, per cohort, from `cohort_corrections.csv`. |
| `09_figures.py` | Kaplan–Meier figures for the survival tree, the OPS and the univariable PET parameters. |
| `10_response_comparison.py` | Selected PET parameters in responders and non-responders (Mann–Whitney U test), also in patients with at least one concordant lesion; box plots. |
| `11_cohort_summary.py` | Tumor burden and lesion phenotypes per cohort (Mann–Whitney U, χ² or Fisher exact test) and lesion counts by phenotype and organ. |
| `run_all.py` | Runs all scripts except `08_review_summary.py` in order (`--skip-rsf` leaves out 07). |

## Usage

```bash
pip install -r analysis/requirements.txt
cd analysis
python run_all.py --config config.yaml
python 08_review_summary.py --derivation ../out_derivation/cohort_corrections.csv \
                            --validation ../out_validation/cohort_corrections.csv
```

Scripts 01, 03 and 04 write the derivation results to `locked/` and must run
before 05, 06 and 09. Results are written to `outputs/`.
