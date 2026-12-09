"""Organ-based PET score (OPS), derived in the derivation cohort.

Points: bone FDG MTV above the derivation median (2), visceral (hepatic or
pulmonary) metastasis (2), lymph node FDG MTV above the derivation median (1).
OPS >= 2 is high risk. Cutoffs are written to ``locked/ops.json``.
"""

import pandas as pd

import common as c


def score(df: pd.DataFrame, spec: dict) -> pd.Series:
    s = pd.Series(0, index=df.index, dtype=int)
    for comp in spec["components"]:
        x = df[comp["variable"]]
        flag = (x > comp["cutoff_value"]) if comp["cutoff_value"] is not None else (x.astype(int) == 1)
        s += flag.astype(int) * comp["points"]
    return s


def main(config=None):
    cfg = c.load_config(config)
    df = c.load_cohort(cfg, "derivation")
    oc = cfg["ops"]
    comps = []
    for comp in oc["components"]:
        value = float(df[comp["variable"]].median()) if comp["cutoff"] == "median" else None
        comps.append({**comp, "cutoff_value": value})
    spec = {"components": comps, "high_risk_min_score": oc["high_risk_min_score"]}
    c.write_json(spec, c.locked(cfg, "ops.json"))

    ops = score(df, spec)
    high = (ops >= spec["high_risk_min_score"]).astype(int)
    rows = []
    for ep in cfg["endpoints"]:
        time, event = c.endpoint(cfg, df, ep)
        row = {"cohort": "derivation", "endpoint": ep, "n_high": int(high.sum()), "n_low": int((1 - high).sum())}
        row.update(c.cox_hr(high, time, event))
        row["logrank_p"] = c.logrank_p(high, time, event)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(c.output(cfg, "ops_derivation.csv"), index=False)
    return spec


if __name__ == "__main__":
    main()
