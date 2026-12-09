"""Tumor burden and lesion phenotypes per cohort.

Patient level: whole-body PSMA and FDG MTV, the PSMA-only share of PSMA MTV and
the FDG-only share of FDG MTV (patients without disease on that tracer are
excluded from the share), and patients with at least one lesion of each
phenotype. Continuous variables: Mann-Whitney U test; categorical variables:
chi-square test, or Fisher exact test when an expected count is below 5.

Lesion level (descriptive): lesions by phenotype and by organ. A merged
concordant lesion counts once and is assigned the organ of its PSMA component.
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact, mannwhitneyu

import common as c


def _cat_p(a: pd.Series, b: pd.Series) -> float:
    table = np.array([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])
    expected = np.outer(table.sum(1), table.sum(0)) / table.sum()
    if (expected < 5).any():
        return float(fisher_exact(table)[1])
    return float(chi2_contingency(table, correction=False)[1])


def patient_level(der: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    def shares(df):
        s = pd.DataFrame(index=df.index)
        s["psma_only_share"] = np.where(df["psma_total_mtv"] > 0, 100 * df["psma_only_mtv"] / df["psma_total_mtv"], np.nan)
        s["fdg_only_share"] = np.where(df["fdg_total_mtv"] > 0, 100 * df["fdg_only_mtv"] / df["fdg_total_mtv"], np.nan)
        return s

    der, val = der.join(shares(der)), val.join(shares(val))
    rows = []
    for v in ("psma_total_mtv", "fdg_total_mtv", "psma_only_share", "fdg_only_share"):
        a, b = der[v].dropna(), val[v].dropna()
        rows.append({"characteristic": v,
                     "derivation": f"{a.median():.1f} ({a.quantile(.25):.1f}-{a.quantile(.75):.1f})",
                     "validation": f"{b.median():.1f} ({b.quantile(.25):.1f}-{b.quantile(.75):.1f})",
                     "p": float(mannwhitneyu(a, b).pvalue)})
    for col, label in (("n_concordant", "patients with >=1 concordant lesion"),
                       ("n_psma_only", "patients with >=1 PSMA-only lesion"),
                       ("n_fdg_only", "patients with >=1 FDG-only lesion")):
        a, b = (der[col] >= 1).astype(int), (val[col] >= 1).astype(int)
        rows.append({"characteristic": label,
                     "derivation": f"{a.sum()} ({100 * a.mean():.1f}%)",
                     "validation": f"{b.sum()} ({100 * b.mean():.1f}%)",
                     "p": _cat_p(a, b)})
    return pd.DataFrame(rows)


def lesion_level(lesions: pd.DataFrame) -> pd.DataFrame:
    """One row per lesion unit: merged concordant lesions once, single-tracer lesions once."""
    conc = lesions[lesions["phenotype"] == "concordant"]
    psma_side = conc[conc["tracer"] == "psma"].sort_values("lesion_id")
    conc_units = psma_side.groupby(["case_id", "concordant_id"], as_index=False).first()[["case_id", "organ"]]
    conc_units["phenotype"] = "concordant"
    single = lesions[lesions["phenotype"] != "concordant"][["case_id", "organ", "phenotype"]]
    units = pd.concat([conc_units, single], ignore_index=True)
    rows = [("all", "total", len(units))]
    rows += [("all", ph, int((units["phenotype"] == ph).sum())) for ph in ("concordant", "psma_only", "fdg_only")]
    for organ in ("bone", "lymph_node", "liver", "lung"):
        u = units[units["organ"] == organ]
        rows.append((organ, "total", len(u)))
        rows += [(organ, ph, int((u["phenotype"] == ph).sum())) for ph in ("concordant", "psma_only", "fdg_only")]
    return pd.DataFrame(rows, columns=["organ", "phenotype", "n"])


def main(config=None):
    cfg = c.load_config(config)
    der, val = c.load_cohort(cfg, "derivation"), c.load_cohort(cfg, "validation")
    patient_level(der, val).to_csv(c.output(cfg, "cohort_summary_patients.csv"), index=False)
    tables = []
    for cohort in cfg["cohorts"]:
        path = cfg["cohorts"][cohort].get("lesions")
        if path and c.resolve(cfg, path).exists():
            t = lesion_level(pd.read_csv(c.resolve(cfg, path)))
            t.insert(0, "cohort", cohort)
            tables.append(t)
    if tables:
        pd.concat(tables, ignore_index=True).to_csv(c.output(cfg, "cohort_summary_lesions.csv"), index=False)


if __name__ == "__main__":
    main()
