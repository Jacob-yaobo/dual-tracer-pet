"""How often segmentation and lesion matching were corrected during review, per cohort.

Reads ``cohort_corrections.csv`` written by ``dualtracer collect``.
"""

import pandas as pd

import common as c


def summarize(corr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = len(corr)
    for tracer in ("fdg", "psma"):
        p = f"segmentation_{tracer}_"
        auto, deleted, added, final = (corr[p + k].sum() for k in ("automatic", "deleted", "added", "final"))
        any_del = int((corr[p + "deleted"] > 0).sum())
        any_add = int((corr[p + "added"] > 0).sum())
        any_corr = int(((corr[p + "deleted"] > 0) | (corr[p + "added"] > 0)).sum())
        rows += [
            ("segmentation", tracer, "automatically segmented lesions", auto, None),
            ("segmentation", tracer, "false-positive lesions deleted", deleted, deleted / auto if auto else None),
            ("segmentation", tracer, "missed lesions added", added, None),
            ("segmentation", tracer, "final lesions after review", final, None),
            ("segmentation", tracer, "patients with >=1 lesion deleted", any_del, any_del / n),
            ("segmentation", tracer, "patients with >=1 lesion added", any_add, any_add / n),
            ("segmentation", tracer, "patients with any segmentation correction", any_corr, any_corr / n),
        ]
    m = "matching_"
    auto, rej, add, final = (corr[m + k].sum() for k in ("automatic", "rejected", "added", "final"))
    any_m = int(((corr[m + "rejected"] > 0) | (corr[m + "added"] > 0)).sum())
    rows += [
        ("matching", "", "automatically proposed correspondences", auto, None),
        ("matching", "", "correspondences rejected", rej, rej / auto if auto else None),
        ("matching", "", "missed correspondences added", add, None),
        ("matching", "", "final concordant lesions", final, None),
        ("matching", "", "concordant", corr[m + "concordant"].sum(), None),
        ("matching", "", "psma_only", corr[m + "psma_only"].sum(), None),
        ("matching", "", "fdg_only", corr[m + "fdg_only"].sum(), None),
        ("matching", "", "patients with any matching correction", any_m, any_m / n),
    ]
    return pd.DataFrame(rows, columns=["step", "tracer", "parameter", "n", "fraction"])


def main(config=None, corrections=None):
    cfg = c.load_config(config)
    tables = []
    for cohort, path in (corrections or {}).items():
        t = summarize(pd.read_csv(path))
        t.insert(0, "cohort", cohort)
        tables.append(t)
    out = pd.concat(tables, ignore_index=True)
    out.to_csv(c.output(cfg, "manual_corrections.csv"), index=False)
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--derivation", required=True, help="cohort_corrections.csv of the derivation cohort")
    ap.add_argument("--validation", required=True, help="cohort_corrections.csv of the validation cohort")
    a = ap.parse_args()
    main(corrections={"derivation": a.derivation, "validation": a.validation})
