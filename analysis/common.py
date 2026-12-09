"""Shared helpers for the statistical analysis scripts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
from lifelines.utils import concordance_index

HERE = Path(__file__).resolve().parent
PET_PARAMETERS = [
    f"{tracer}_{s}_{m}"
    for tracer, tl in (("psma", "tlp"), ("fdg", "tlg"))
    for s in ("total", "concordant", "only")
    for m in ("mtv", "suvmax", "suvmean", tl)
]


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else HERE / "config.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["_base"] = path.parent
    return cfg


def resolve(cfg: dict, rel: str) -> Path:
    return (cfg["_base"] / rel).resolve()


def load_cohort(cfg: dict, name: str) -> pd.DataFrame:
    spec = cfg["cohorts"][name]
    idc = cfg["id_column"]
    feats = pd.read_csv(resolve(cfg, spec["features"]))
    clin = pd.read_csv(resolve(cfg, spec["clinical"]))
    return clin.merge(feats, on=idc, how="inner", validate="one_to_one")


def endpoint(cfg: dict, df: pd.DataFrame, name: str) -> tuple[pd.Series, pd.Series]:
    ep = cfg["endpoints"][name]
    return df[ep["time"]].astype(float), df[ep["event"]].astype(int)


def is_binary(x: pd.Series) -> bool:
    return set(pd.unique(x.dropna())) <= {0, 1}


def dichotomize(x: pd.Series, cutoff: float | None) -> pd.Series:
    """1 if above the cutoff (median split); binary variables are returned unchanged."""
    if cutoff is None:
        return x.astype(int)
    return (x > cutoff).astype(int)


def cutoff_for(x: pd.Series) -> float | None:
    return None if is_binary(x) else float(np.median(x.dropna()))


def cox_hr(group: pd.Series, time: pd.Series, event: pd.Series) -> dict:
    df = pd.DataFrame({"x": group.astype(float), "t": time, "e": event}).dropna()
    if df["x"].nunique() < 2:
        return {"hr": np.nan, "hr_lower": np.nan, "hr_upper": np.nan, "cox_p": np.nan}
    cph = CoxPHFitter().fit(df, duration_col="t", event_col="e")
    s = cph.summary.loc["x"]
    return {
        "hr": float(s["exp(coef)"]),
        "hr_lower": float(s["exp(coef) lower 95%"]),
        "hr_upper": float(s["exp(coef) upper 95%"]),
        "cox_p": float(s["p"]),
    }


def logrank_p(group: pd.Series, time: pd.Series, event: pd.Series) -> float:
    m = group.notna()
    g, t, e = group[m], time[m], event[m]
    if g.nunique() < 2:
        return np.nan
    if g.nunique() == 2:
        a, b = sorted(g.unique())
        return float(logrank_test(t[g == a], t[g == b], e[g == a], e[g == b]).p_value)
    return float(multivariate_logrank_test(t, g, e).p_value)


def harrell_c(risk: pd.Series, time: pd.Series, event: pd.Series) -> float:
    """Harrell's C-index; higher ``risk`` means shorter survival."""
    return float(concordance_index(time, -np.asarray(risk, dtype=float), event))


def km_median(time: pd.Series, event: pd.Series) -> float:
    from lifelines import KaplanMeierFitter

    return float(KaplanMeierFitter().fit(time, event).median_survival_time_)


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float))


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def locked(cfg: dict, name: str) -> Path:
    return resolve(cfg, cfg["locked_dir"]) / name


def output(cfg: dict, name: str) -> Path:
    p = resolve(cfg, cfg["output_dir"]) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def has_endpoint(cfg: dict, df: pd.DataFrame, name: str) -> bool:
    ep = cfg["endpoints"][name]
    return ep["time"] in df and ep["event"] in df and df[ep["event"]].notna().any()
