"""Univariable analysis in the derivation cohort.

Every variable (clinical variables and the 24 PET parameters) is dichotomized at
the derivation-cohort median (binary variables are used as is). For each end
point, Kaplan-Meier groups are compared with the log-rank test and a univariable
Cox model gives the HR. Log-rank P values are adjusted with the
Benjamini-Hochberg procedure across all tested variables, separately for each
end point. The median cutoffs are written to ``locked/cutoffs.json``.
"""

import pandas as pd
from statsmodels.stats.multitest import multipletests

import common as c


def main(config=None):
    cfg = c.load_config(config)
    df = c.load_cohort(cfg, "derivation")
    variables = list(cfg["clinical_variables"]) + c.PET_PARAMETERS
    cutoffs = {v: c.cutoff_for(df[v]) for v in variables}
    c.write_json({"cohort": "derivation", "cutoffs": cutoffs}, c.locked(cfg, "cutoffs.json"))

    tables = []
    for ep in cfg["endpoints"]:
        time, event = c.endpoint(cfg, df, ep)
        rows = []
        for v in variables:
            g = c.dichotomize(df[v], cutoffs[v])
            row = {"endpoint": ep, "variable": v, "cutoff": cutoffs[v],
                   "n_low": int((g == 0).sum()), "n_high": int((g == 1).sum())}
            row.update(c.cox_hr(g, time, event))
            row["logrank_p"] = c.logrank_p(g, time, event)
            rows.append(row)
        t = pd.DataFrame(rows)
        ok = t["logrank_p"].notna()
        t.loc[ok, "q"] = multipletests(t.loc[ok, "logrank_p"], method=cfg["fdr_method"])[1]
        tables.append(t)
    out = pd.concat(tables, ignore_index=True)
    out.to_csv(c.output(cfg, "univariable_derivation.csv"), index=False)
    return out


if __name__ == "__main__":
    main()
