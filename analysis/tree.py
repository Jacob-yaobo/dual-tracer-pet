"""Two-step Kaplan-Meier survival tree.

Level 1 splits the cohort with the whole-body parameter whose median split gives
the smallest log-rank P value. Level 2 splits each level-1 group with the
lesion-phenotype parameter that gives the smallest log-rank P value within that
group. All splits use the derivation-cohort median of the parameter; a split is
only considered when both resulting groups contain at least ``min_group_size``
patients. The tree yields four groups.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import common as c


def _best_split(df, candidates, cutoffs, time, event, min_n):
    best = None
    for v in candidates:
        g = c.dichotomize(df[v], cutoffs[v])
        if (g == 0).sum() < min_n or (g == 1).sum() < min_n:
            continue
        p = c.logrank_p(g, time.loc[df.index], event.loc[df.index])
        if np.isnan(p):
            continue
        if best is None or p < best["p"]:
            best = {"variable": v, "cutoff": cutoffs[v], "p": float(p)}
    if best is None:
        raise ValueError("no admissible split; check min_group_size and candidates")
    return best


def derive(df, time, event, level1, level2, cutoffs, min_n=8) -> dict:
    root = _best_split(df, level1, cutoffs, time, event, min_n)
    g1 = c.dichotomize(df[root["variable"]], root["cutoff"])
    children = {}
    for side in (0, 1):
        sub = df[g1 == side]
        children[str(side)] = _best_split(sub, level2, cutoffs, time, event, min_n)
    tree = {"level1": root, "level2": children}
    groups = assign(df, tree)
    rate = {}
    for gname in sorted(groups.unique()):
        m = groups == gname
        rate[gname] = float(event[m].sum() / time[m].sum())
    order = sorted(rate, key=lambda k: rate[k])
    tree["groups"] = {g: {"risk_rank": i + 1, "event_rate_derivation": rate[g]} for i, g in enumerate(order)}
    return tree


def assign(df: pd.DataFrame, tree: dict) -> pd.Series:
    r = tree["level1"]
    g1 = c.dichotomize(df[r["variable"]], r["cutoff"])
    labels = pd.Series(index=df.index, dtype=object)
    for side in (0, 1):
        ch = tree["level2"][str(side)]
        m = g1 == side
        g2 = c.dichotomize(df.loc[m, ch["variable"]], ch["cutoff"])
        labels[m] = [f"{side}{x}" for x in g2]
    return labels


def risk_score(df: pd.DataFrame, tree: dict) -> pd.Series:
    groups = assign(df, tree)
    return groups.map(lambda g: tree["groups"][g]["risk_rank"]).astype(float)
