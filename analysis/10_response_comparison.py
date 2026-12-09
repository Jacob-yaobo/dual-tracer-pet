"""Baseline PET parameters in responders and non-responders.

The response column (1 = response, 0 = no response, empty = not evaluable) and
the compared parameters are set in ``config.yaml``. Groups are compared with the
Mann-Whitney U test in each cohort. The ``subset_variable`` is additionally
compared in patients with at least one concordant lesion.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import mannwhitneyu

import common as c


def compare(df: pd.DataFrame, variable: str, response: str) -> dict:
    d = df[[variable, response]].dropna()
    r, n = d.loc[d[response] == 1, variable], d.loc[d[response] == 0, variable]
    p = mannwhitneyu(r, n, alternative="two-sided").pvalue if len(r) and len(n) else float("nan")
    return {
        "variable": variable, "n": len(d), "n_responders": len(r),
        "median_responders": r.median(), "q1_responders": r.quantile(0.25), "q3_responders": r.quantile(0.75),
        "median_nonresponders": n.median(), "q1_nonresponders": n.quantile(0.25), "q3_nonresponders": n.quantile(0.75),
        "mannwhitney_p": float(p),
    }


def main(config=None):
    cfg = c.load_config(config)
    pc = cfg["response"]
    resp = pc["response_column"]
    rows = []
    for cohort in cfg["cohorts"]:
        df = c.load_cohort(cfg, cohort)
        if resp not in df:
            continue
        for v in pc["variables"]:
            rows.append({"cohort": cohort, "subset": "all", **compare(df, v, resp)})
        sens = df[df["n_concordant"] >= 1]
        rows.append({"cohort": cohort, "subset": ">=1 concordant lesion",
                     **compare(sens, pc["subset_variable"], resp)})

        fig, axes = plt.subplots(1, 2, figsize=(7, 3.5))
        for ax, (data, v, title) in zip(axes, (
            (df, pc["variables"][0], "all patients"),
            (sens, pc["subset_variable"], ">= 1 concordant lesion"),
        )):
            d = data[[v, resp]].dropna()
            ax.boxplot([d.loc[d[resp] == 0, v], d.loc[d[resp] == 1, v]], whis=1.5)
            ax.set_xticks([1, 2], ["Non-responders", "Responders"])
            ax.set_ylabel(v)
            ax.set_title(f"{cohort}: {title}", fontsize=9)
        fig.tight_layout()
        fig.savefig(c.output(cfg, f"fig_response_{cohort}.png"), dpi=200)
        plt.close(fig)
    out = pd.DataFrame(rows)
    out.to_csv(c.output(cfg, "response_comparison.csv"), index=False)
    return out


if __name__ == "__main__":
    main()
