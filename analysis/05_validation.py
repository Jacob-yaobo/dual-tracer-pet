"""Apply the locked derivation-cohort results to the validation cohort.

* PET parameters with P < alpha for the selection end point (log-rank, derivation
  cohort) are tested with their derivation-cohort cutoffs; Benjamini-Hochberg
  adjustment across these parameters.
* The survival tree and the OPS are applied with their derivation-cohort
  structure and cutoffs.
"""

import pandas as pd
from statsmodels.stats.multitest import multipletests

import common as c
import tree
from importlib import import_module

ops_module = import_module("04_ops")


def main(config=None):
    cfg = c.load_config(config)
    val = c.load_cohort(cfg, "validation")
    cutoffs = c.read_json(c.locked(cfg, "cutoffs.json"))["cutoffs"]
    uni = pd.read_csv(c.output(cfg, "univariable_derivation.csv"))
    vc = cfg["validation"]
    sel = uni[(uni["endpoint"] == vc["endpoint"]) & uni["variable"].isin(c.PET_PARAMETERS)
              & (uni["logrank_p"] < vc["alpha"])]["variable"].tolist()

    rows = []
    for ep in cfg["endpoints"]:
        if not c.has_endpoint(cfg, val, ep):
            continue
        time, event = c.endpoint(cfg, val, ep)
        part = []
        for v in sel:
            g = c.dichotomize(val[v], cutoffs[v])
            row = {"endpoint": ep, "variable": v, "cutoff": cutoffs[v],
                   "n_low": int((g == 0).sum()), "n_high": int((g == 1).sum())}
            row.update(c.cox_hr(g, time, event))
            row["logrank_p"] = c.logrank_p(g, time, event)
            part.append(row)
        part = pd.DataFrame(part)
        if len(part):
            ok = part["logrank_p"].notna()
            part.loc[ok, "q"] = multipletests(part.loc[ok, "logrank_p"], method=cfg["fdr_method"])[1]
        rows.append(part)
    pd.concat(rows, ignore_index=True).to_csv(c.output(cfg, "validation_locked_parameters.csv"), index=False)

    trees = c.read_json(c.locked(cfg, "survival_tree.json"))
    tree_rows = []
    for ep, t in trees.items():
        if not c.has_endpoint(cfg, val, ep):
            continue
        time, event = c.endpoint(cfg, val, ep)
        groups = tree.assign(val, t)
        for g in sorted(groups.unique()):
            m = groups == g
            tree_rows.append({"endpoint": ep, "group": g, "n": int(m.sum()), "events": int(event[m].sum()),
                              "median_survival": c.km_median(time[m], event[m])})
        tree_rows.append({"endpoint": ep, "group": "global", "logrank_p": c.logrank_p(groups, time, event),
                          "c_index": c.harrell_c(tree.risk_score(val, t), time, event)})
        for side in ("0", "1"):
            m = c.dichotomize(val[t["level1"]["variable"]], t["level1"]["cutoff"]) == int(side)
            g2 = groups[m]
            tree_rows.append({"endpoint": ep, "group": f"level2_split_in_{side}",
                              "logrank_p": c.logrank_p(g2, time[m], event[m])})
    pd.DataFrame(tree_rows).to_csv(c.output(cfg, "validation_survival_tree.csv"), index=False)

    spec = c.read_json(c.locked(cfg, "ops.json"))
    ops = ops_module.score(val, spec)
    high = (ops >= spec["high_risk_min_score"]).astype(int)
    ops_rows = []
    for ep in cfg["endpoints"]:
        if not c.has_endpoint(cfg, val, ep):
            continue
        time, event = c.endpoint(cfg, val, ep)
        row = {"cohort": "validation", "endpoint": ep, "n_high": int(high.sum()), "n_low": int((1 - high).sum())}
        row.update(c.cox_hr(high, time, event))
        row["logrank_p"] = c.logrank_p(high, time, event)
        ops_rows.append(row)
    pd.DataFrame(ops_rows).to_csv(c.output(cfg, "ops_validation.csv"), index=False)


if __name__ == "__main__":
    main()
