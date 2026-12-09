"""Comparison of the survival tree with conventional approaches.

Approaches per cohort and end point:
* mismatch: at least one FDG-positive lesion without a matching PSMA-positive lesion;
* whole-body FDG MTV split at the derivation-cohort median (binary);
* whole-body FDG MTV as a continuous variable (C-index only);
* the locked two-step survival tree (four groups).

Delta C (tree minus comparator) with 95% CIs from paired patient-level bootstrap
resamples.
"""

import numpy as np
import pandas as pd

import common as c
import tree


def _bootstrap_delta(r_tree, r_cmp, time, event, n, seed):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(time))
    t, e = time.to_numpy(), event.to_numpy()
    a, b = np.asarray(r_tree, float), np.asarray(r_cmp, float)
    deltas = []
    for _ in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        if e[s].sum() == 0:
            continue
        deltas.append(c.harrell_c(pd.Series(a[s]), pd.Series(t[s]), pd.Series(e[s]))
                      - c.harrell_c(pd.Series(b[s]), pd.Series(t[s]), pd.Series(e[s])))
    return float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def main(config=None):
    cfg = c.load_config(config)
    cc = cfg["comparators"]
    cutoffs = c.read_json(c.locked(cfg, "cutoffs.json"))["cutoffs"]
    trees = c.read_json(c.locked(cfg, "survival_tree.json"))
    rows = []
    for cohort in cfg["cohorts"]:
        df = c.load_cohort(cfg, cohort).reset_index(drop=True)
        for ep, t in trees.items():
            if not c.has_endpoint(cfg, df, ep):
                continue
            time, event = c.endpoint(cfg, df, ep)
            r_tree = tree.risk_score(df, t)
            c_tree = c.harrell_c(r_tree, time, event)
            groups = tree.assign(df, t)
            approaches = {
                "mismatch": df[cc["mismatch_variable"]].astype(int),
                "whole_body_binary": c.dichotomize(df[cc["whole_body_variable"]], cutoffs[cc["whole_body_variable"]]),
                "whole_body_continuous": df[cc["whole_body_variable"]].astype(float),
            }
            for name, risk in approaches.items():
                row = {"cohort": cohort, "endpoint": ep, "approach": name,
                       "c_index": c.harrell_c(risk, time, event)}
                if name != "whole_body_continuous":
                    row.update(c.cox_hr(risk, time, event))
                    row["logrank_p"] = c.logrank_p(risk, time, event)
                lo, hi = _bootstrap_delta(r_tree, risk, time, event, cc["bootstrap_resamples"], cfg["random_seed"])
                row.update({"delta_c": c_tree - row["c_index"], "delta_c_lower": lo, "delta_c_upper": hi})
                rows.append(row)
            rows.append({"cohort": cohort, "endpoint": ep, "approach": "survival_tree",
                         "c_index": c_tree, "logrank_p": c.logrank_p(groups, time, event)})
    out = pd.DataFrame(rows)
    out.to_csv(c.output(cfg, "comparators.csv"), index=False)
    return out


if __name__ == "__main__":
    main()
