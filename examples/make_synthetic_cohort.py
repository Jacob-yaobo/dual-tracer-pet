"""Create synthetic patient-level tables with the same columns as the framework output.

The values are random and carry no clinical meaning; they only make it possible to
run the analysis scripts end to end.

    python examples/make_synthetic_cohort.py --out analysis/data
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dualtracer.features import pet_parameter_names  # noqa: E402


def cohort(n: int, rng: np.random.Generator, prefix: str, with_os: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    burden = rng.lognormal(3.0, 1.2, n)
    feats = {"case_id": [f"{prefix}{i:03d}" for i in range(n)]}
    for name in pet_parameter_names():
        scale = rng.uniform(0.3, 1.5)
        noise = rng.lognormal(0, 0.7, n)
        feats[name] = burden * scale * noise if not name.endswith(("suvmax", "suvmean")) else 5 + 3 * noise
    feats["fdg_bone_mtv"] = burden * rng.lognormal(0, 0.5, n)
    feats["fdg_lymph_node_mtv"] = burden * rng.lognormal(-1, 0.7, n)
    feats["visceral_metastasis"] = rng.binomial(1, 0.15, n)
    feats["n_concordant"] = rng.poisson(6, n)
    feats["n_psma_only"] = rng.poisson(12, n)
    feats["n_fdg_only"] = rng.poisson(3, n)
    feats["mismatch"] = (feats["n_fdg_only"] >= 1).astype(int)
    feats = pd.DataFrame(feats)
    hazard = 0.05 * (burden / np.median(burden)) ** 0.5
    t = rng.exponential(1 / hazard)
    cens = rng.uniform(6, 30, n)
    clin = pd.DataFrame({
        "case_id": feats["case_id"],
        "age": rng.normal(72, 7, n).round(),
        "psa": rng.lognormal(3.5, 1.2, n),
        "pfs_months": np.minimum(t, cens).round(2),
        "pfs_event": (t <= cens).astype(int),
    })
    clin["psa50"] = rng.binomial(1, 0.5, n).astype(float)
    clin.loc[rng.choice(n, 3, replace=False), "psa50"] = np.nan
    if with_os:
        t2 = t * rng.uniform(1.3, 2.5, n)
        clin["os_months"] = np.minimum(t2, cens * 1.5).round(2)
        clin["os_event"] = (t2 <= cens * 1.5).astype(int)
    return feats, clin


def lesions(feats: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    organs = ["bone", "lymph_node", "liver", "lung"]
    p = [0.8, 0.17, 0.015, 0.015]
    for r in feats.itertuples(index=False):
        lid = {"psma": 0, "fdg": 0}
        for k in range(1, r.n_concordant + 1):
            organ = rng.choice(organs, p=p)
            for tracer in ("psma", "fdg"):
                lid[tracer] += 1
                rows.append((r.case_id, tracer, lid[tracer], "concordant", k, organ))
        for tracer, ph, cnt in (("psma", "psma_only", r.n_psma_only), ("fdg", "fdg_only", r.n_fdg_only)):
            for _ in range(cnt):
                lid[tracer] += 1
                rows.append((r.case_id, tracer, lid[tracer], ph, None, rng.choice(organs, p=p)))
    return pd.DataFrame(rows, columns=["case_id", "tracer", "lesion_id", "phenotype", "concordant_id", "organ"])


def main(out: Path, seed: int = 0):
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    for name, n, prefix, with_os in (("derivation", 60, "D", True), ("validation", 60, "V", False)):
        f, cl = cohort(n, rng, prefix, with_os)
        f.to_csv(out / f"{name}_patient_features.csv", index=False)
        cl.to_csv(out / f"{name}_clinical.csv", index=False)
        lesions(f, rng).to_csv(out / f"{name}_lesion_features.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("analysis/data"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.out, a.seed)
