"""Kaplan-Meier figures: survival tree groups, OPS and univariable PET parameters."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from lifelines import KaplanMeierFitter

import common as c
import tree
from importlib import import_module

ops_module = import_module("04_ops")


def km_plot(ax, groups: pd.Series, time, event, title, labels=None):
    for g in sorted(groups.dropna().unique()):
        m = groups == g
        KaplanMeierFitter().fit(time[m], event[m], label=(labels or {}).get(g, str(g))).plot_survival_function(
            ax=ax, ci_show=True)
    p = c.logrank_p(groups, time, event)
    ax.set_title(f"{title}\nlog-rank P = {p:.3g}", fontsize=9)
    ax.set_xlabel("Months")
    ax.set_ylabel("Survival probability")


def main(config=None, top_n=6):
    cfg = c.load_config(config)
    cutoffs = c.read_json(c.locked(cfg, "cutoffs.json"))["cutoffs"]
    trees = c.read_json(c.locked(cfg, "survival_tree.json"))
    spec = c.read_json(c.locked(cfg, "ops.json"))
    uni = pd.read_csv(c.output(cfg, "univariable_derivation.csv"))
    for cohort in cfg["cohorts"]:
        df = c.load_cohort(cfg, cohort)
        for ep, t in trees.items():
            if not c.has_endpoint(cfg, df, ep):
                continue
            time, event = c.endpoint(cfg, df, ep)
            fig, ax = plt.subplots(figsize=(5, 4))
            km_plot(ax, tree.assign(df, t), time, event, f"{cohort} {ep.upper()}: survival tree")
            fig.tight_layout()
            fig.savefig(c.output(cfg, f"fig_tree_{cohort}_{ep}.png"), dpi=200)
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(5, 4))
            high = (ops_module.score(df, spec) >= spec["high_risk_min_score"]).astype(int)
            km_plot(ax, high, time, event, f"{cohort} {ep.upper()}: OPS", {0: "OPS 0-1", 1: "OPS >= 2"})
            fig.tight_layout()
            fig.savefig(c.output(cfg, f"fig_ops_{cohort}_{ep}.png"), dpi=200)
            plt.close(fig)

            top = (uni[(uni["endpoint"] == ep) & uni["variable"].isin(c.PET_PARAMETERS)]
                   .nsmallest(top_n, "logrank_p")["variable"].tolist())
            fig, axes = plt.subplots(2, (len(top) + 1) // 2, figsize=(4 * ((len(top) + 1) // 2), 7), squeeze=False)
            for ax, v in zip(axes.ravel(), top):
                g = c.dichotomize(df[v], cutoffs[v])
                km_plot(ax, g, time, event, f"{v} (cutoff {cutoffs[v]:.3g})", {0: "<= cutoff", 1: "> cutoff"})
            fig.tight_layout()
            fig.savefig(c.output(cfg, f"fig_univariable_{cohort}_{ep}.png"), dpi=200)
            plt.close(fig)


if __name__ == "__main__":
    main()
