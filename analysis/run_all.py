"""Run all analysis scripts except 08_review_summary in order."""

import argparse
from importlib import import_module


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--skip-rsf", action="store_true")
    a = ap.parse_args()
    steps = ["01_univariable", "02_power", "03_survival_tree", "04_ops", "05_validation", "06_comparators"]
    if not a.skip_rsf:
        steps.append("07_random_survival_forest")
    steps += ["09_figures", "10_response_comparison", "11_cohort_summary"]
    for s in steps:
        print(f"running {s}")
        import_module(s).main(a.config)


if __name__ == "__main__":
    main()
