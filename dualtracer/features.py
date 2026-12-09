"""PET parameters at lesion and patient level.

All parameters are measured on the PET image of each tracer in its native image
space. For a set of voxels, SUVmax is the maximum and SUVmean the mean SUV of the
included voxels, MTV is their total volume in mL, and total lesion glycolysis
(TLG, FDG) or total lesion PSMA (TLP, PSMA) is MTV x SUVmean.

Patient-level parameters are calculated on the complete reviewed mask of each
tracer (whole body) and on its concordant and single-tracer parts:
2 tracers x 3 lesion sets x 4 measures = 24 parameters. Organ-specific
parameters are calculated in the same way from the lesions assigned to each
organ group. An empty lesion set yields 0 for all four measures.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .matching import CONCORDANT, FDG_ONLY, PSMA_ONLY

TL_NAME = {"psma": "tlp", "fdg": "tlg"}
SINGLE = {"psma": PSMA_ONLY, "fdg": FDG_ONLY}
LESION_SETS = ("total", "concordant", "only")


def measure(suv: np.ndarray, mask: np.ndarray, voxel_volume_ml: float, tracer: str) -> dict:
    values = suv[mask]
    tl = TL_NAME[tracer]
    if values.size == 0:
        return {"mtv": 0.0, "suvmax": 0.0, "suvmean": 0.0, tl: 0.0}
    mtv = values.size * voxel_volume_ml
    suvmean = float(values.mean())
    return {"mtv": float(mtv), "suvmax": float(values.max()), "suvmean": suvmean, tl: float(mtv * suvmean)}


def lesion_features(
    tracer: str,
    suv: np.ndarray,
    labels: np.ndarray,
    voxel_volume_ml: float,
    phenotypes: pd.DataFrame,
    organs: pd.DataFrame | None = None,
) -> pd.DataFrame:
    ph = phenotypes[phenotypes["tracer"] == tracer].set_index("lesion_id")
    org = organs.set_index("lesion_id")["organ"] if organs is not None else None
    rows = []
    for lid in ph.index:
        m = measure(suv, labels == lid, voxel_volume_ml, tracer)
        row = {"tracer": tracer, "lesion_id": int(lid), "phenotype": ph.at[lid, "phenotype"],
               "concordant_id": ph.at[lid, "concordant_id"]}
        if org is not None:
            row["organ"] = org.get(lid, "")
        row.update(m)
        rows.append(row)
    return pd.DataFrame(rows)


def _set_mask(labels: np.ndarray, ids) -> np.ndarray:
    return np.isin(labels, np.asarray(list(ids), dtype=labels.dtype)) & (labels > 0)


def patient_features(
    case_id: str,
    images: dict,
    phenotypes: pd.DataFrame,
    organs: dict | None = None,
    organ_groups=("bone", "lymph_node", "liver", "lung"),
    visceral_groups=("liver", "lung"),
) -> dict:
    """Patient-level parameters.

    ``images[tracer]`` is a dict with ``suv`` (array), ``labels`` (array) and
    ``voxel_volume_ml``; ``organs[tracer]`` is a DataFrame with ``lesion_id`` and
    ``organ``.
    """
    out: dict = {"case_id": case_id}
    for tracer in ("psma", "fdg"):
        img = images[tracer]
        ph = phenotypes[phenotypes["tracer"] == tracer]
        sets = {
            "total": ph["lesion_id"],
            "concordant": ph.loc[ph["phenotype"] == CONCORDANT, "lesion_id"],
            "only": ph.loc[ph["phenotype"] == SINGLE[tracer], "lesion_id"],
        }
        for set_name in LESION_SETS:
            mask = _set_mask(img["labels"], sets[set_name])
            for k, v in measure(img["suv"], mask, img["voxel_volume_ml"], tracer).items():
                out[f"{tracer}_{set_name}_{k}"] = v
        if organs is not None:
            org = organs[tracer]
            for group in organ_groups:
                ids = org.loc[org["organ"] == group, "lesion_id"]
                mask = _set_mask(img["labels"], ids)
                for k, v in measure(img["suv"], mask, img["voxel_volume_ml"], tracer).items():
                    out[f"{tracer}_{group}_{k}"] = v
                out[f"{tracer}_{group}_n_lesions"] = int(len(ids))

    n_conc = phenotypes["concordant_id"].dropna().nunique()
    out["n_concordant"] = int(n_conc)
    out["n_psma_only"] = int((phenotypes["phenotype"] == PSMA_ONLY).sum())
    out["n_fdg_only"] = int((phenotypes["phenotype"] == FDG_ONLY).sum())
    out["mismatch"] = int(out["n_fdg_only"] >= 1)
    if organs is not None:
        visceral = any(organs[t]["organ"].isin(visceral_groups).any() for t in ("psma", "fdg"))
        out["visceral_metastasis"] = int(visceral)
    return out


def pet_parameter_names() -> list[str]:
    """The 24 patient-level PET parameters."""
    names = []
    for tracer in ("psma", "fdg"):
        for set_name in LESION_SETS:
            for m in ("mtv", "suvmax", "suvmean", TL_NAME[tracer]):
                names.append(f"{tracer}_{set_name}_{m}")
    return names
