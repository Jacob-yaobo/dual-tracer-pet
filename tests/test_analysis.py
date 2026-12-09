import shutil
from importlib import import_module
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_schoenfeld_detectable_hr():
    import math

    from scipy.stats import norm

    power = import_module("02_power")
    # D = 4 (z_{1-a/2} + z_{1-b})^2 / (ln HR)^2  ->  HR = exp(2 (z_a + z_b) / sqrt(D))
    expected = math.exp(2 * (norm.ppf(0.975) + norm.ppf(0.8)) / math.sqrt(100))
    assert power.detectable_hr(100) == pytest.approx(expected, rel=1e-6)
    assert power.detectable_hr(100, power=0.9) > power.detectable_hr(100)
    assert power.detectable_hr(200) < power.detectable_hr(100)


def test_analysis_runs_on_synthetic_data(tmp_path):
    import runpy

    runpy.run_path(str(ROOT / "examples" / "make_synthetic_cohort.py"), run_name="not_main")["main"](tmp_path / "data")
    cfg = yaml.safe_load((ROOT / "analysis" / "config.yaml").read_text())
    cfg["clinical_variables"] = ["age", "psa"]
    cfg["comparators"]["bootstrap_resamples"] = 50
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    config = str(tmp_path / "config.yaml")
    for step in ("01_univariable", "02_power", "03_survival_tree", "04_ops", "05_validation", "06_comparators",
                 "10_response_comparison", "11_cohort_summary"):
        import_module(step).main(config)
    assert (tmp_path / "locked" / "survival_tree.json").exists()
    assert (tmp_path / "outputs" / "comparators.csv").exists()
    assert (tmp_path / "outputs" / "response_comparison.csv").exists()
    assert (tmp_path / "outputs" / "cohort_summary_lesions.csv").exists()


def test_lesion_level_counts_merged_concordant_once():
    import pandas as pd

    desc = import_module("11_cohort_summary")
    les = pd.DataFrame({
        "case_id": ["a"] * 5,
        "tracer": ["psma", "psma", "fdg", "psma", "fdg"],
        "lesion_id": [1, 2, 1, 3, 2],
        "phenotype": ["concordant", "concordant", "concordant", "psma_only", "fdg_only"],
        "concordant_id": [1, 1, 1, None, None],
        "organ": ["bone", "bone", "bone", "liver", "lymph_node"],
    })
    t = desc.lesion_level(les).set_index(["organ", "phenotype"])["n"]
    assert t[("all", "total")] == 3
    assert t[("bone", "concordant")] == 1
