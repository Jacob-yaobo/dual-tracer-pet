"""Minimum detectable hazard ratio (Schoenfeld approximation).

D = 4 (z_{1-alpha/2} + z_{1-beta})^2 / (ln HR)^2 for two equal groups,
solved for HR given the observed number of events D.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

import common as c


def detectable_hr(events: int, alpha: float = 0.05, power: float = 0.8) -> float:
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return float(np.exp(np.sqrt(4 * z**2 / events)))


def main(config=None):
    cfg = c.load_config(config)
    rows = []
    for cohort in cfg["cohorts"]:
        df = c.load_cohort(cfg, cohort)
        for ep in cfg["endpoints"]:
            if not c.has_endpoint(cfg, df, ep):
                continue
            _, event = c.endpoint(cfg, df, ep)
            d = int(event.sum())
            if d == 0:
                continue
            for pw in cfg["power"]["power"]:
                rows.append({"cohort": cohort, "endpoint": ep, "patients": len(df), "events": d,
                             "power": pw, "detectable_hr": detectable_hr(d, cfg["power"]["alpha"], pw)})
    out = pd.DataFrame(rows)
    out.to_csv(c.output(cfg, "minimum_detectable_hr.csv"), index=False)
    return out


if __name__ == "__main__":
    main()
