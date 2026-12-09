"""Derive the two-step survival tree in the derivation cohort and lock it."""

import pandas as pd

import common as c
import tree


def main(config=None):
    cfg = c.load_config(config)
    df = c.load_cohort(cfg, "derivation")
    cutoffs = c.read_json(c.locked(cfg, "cutoffs.json"))["cutoffs"]
    tc = cfg["survival_tree"]
    all_trees = {}
    rows = []
    for ep in tc["endpoints"]:
        time, event = c.endpoint(cfg, df, ep)
        t = tree.derive(df, time, event, tc["level1_candidates"], tc["level2_candidates"], cutoffs, tc["min_group_size"])
        groups = tree.assign(df, t)
        t["global_logrank_p"] = c.logrank_p(groups, time, event)
        t["c_index"] = c.harrell_c(tree.risk_score(df, t), time, event)
        all_trees[ep] = t
        for g in sorted(groups.unique()):
            m = groups == g
            rows.append({"endpoint": ep, "group": g, "n": int(m.sum()), "events": int(event[m].sum()),
                         "median_survival": c.km_median(time[m], event[m])})
    c.write_json(all_trees, c.locked(cfg, "survival_tree.json"))
    out = pd.DataFrame(rows)
    out.to_csv(c.output(cfg, "survival_tree_derivation.csv"), index=False)
    return all_trees


if __name__ == "__main__":
    main()
