"""Random survival forest on the PET parameters of the derivation cohort.

Reports the cross-validated C-index and permutation importance of each parameter.
"""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv

import common as c


def _model(rc, seed):
    return RandomSurvivalForest(
        n_estimators=rc["n_estimators"],
        min_samples_split=rc["min_samples_split"],
        min_samples_leaf=rc["min_samples_leaf"],
        max_features=rc["max_features"],
        random_state=seed,
        n_jobs=-1,
    )


def main(config=None, endpoint="pfs"):
    cfg = c.load_config(config)
    rc, seed = cfg["rsf"], cfg["random_seed"]
    df = c.load_cohort(cfg, "derivation")
    time, event = c.endpoint(cfg, df, endpoint)
    X = df[c.PET_PARAMETERS].to_numpy(float)
    y = Surv.from_arrays(event.astype(bool).to_numpy(), time.to_numpy())

    scores = []
    for train, test in KFold(rc["cv_folds"], shuffle=True, random_state=seed).split(X):
        m = _model(rc, seed).fit(X[train], y[train])
        scores.append(m.score(X[test], y[test]))
    model = _model(rc, seed).fit(X, y)
    imp = permutation_importance(model, X, y, n_repeats=rc["permutation_repeats"], random_state=seed)
    out = pd.DataFrame({"variable": c.PET_PARAMETERS, "importance_mean": imp.importances_mean,
                        "importance_sd": imp.importances_std}).sort_values("importance_mean", ascending=False)
    out.to_csv(c.output(cfg, f"rsf_importance_{endpoint}.csv"), index=False)
    pd.DataFrame({"fold": range(1, len(scores) + 1), "c_index": scores}).to_csv(
        c.output(cfg, f"rsf_cv_{endpoint}.csv"), index=False)
    return float(np.mean(scores)), out


if __name__ == "__main__":
    main()
