"""Per-case pipeline. Each step reads the outputs of the previous one from disk."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import anatomy, features, io, lesions, matching, review
from .io import TRACERS, CasePaths

DEFAULT_CONFIG = Path(__file__).resolve().parent / "default_config.yaml"


def load_config(path: str | Path | None = None) -> dict:
    with open(path or DEFAULT_CONFIG) as fh:
        return yaml.safe_load(fh)


# 1. segmentation ---------------------------------------------------------

def segment(case: CasePaths, segmenter) -> None:
    for tracer in TRACERS:
        segmenter.segment(case.pet(tracer), tracer, case.auto_mask(tracer))


# 2. lesion partition ---------------------------------------------------------

def partition_automatic(case: CasePaths, cfg: dict) -> None:
    """Split automated masks into lesions and write the masks for physician review."""
    lc = cfg["lesions"]
    for tracer in TRACERS:
        mask_img = io.read_image(case.auto_mask(tracer))
        labels = lesions.label_lesions(
            io.to_array(mask_img), io.voxel_volume_ml(mask_img), lc["connectivity"], lc["min_volume_ml"]
        )
        io.write_image(io.from_array(labels.astype(np.uint32), mask_img), case.auto_labels(tracer))
        review_mask = io.from_array((labels > 0).astype(np.uint8), mask_img)
        io.write_image(review_mask, case.out / "review" / f"{tracer}_mask_for_review.nii.gz")


def partition_reviewed(case: CasePaths, cfg: dict) -> dict:
    """Split reviewed masks into the final lesions and count segmentation corrections.

    If no reviewed mask exists, the automated result is used unchanged.
    """
    lc = cfg["lesions"]
    stats = {}
    for tracer in TRACERS:
        reviewed_path = case.reviewed_mask(tracer)
        if not reviewed_path.exists():
            shutil.copy(case.out / "review" / f"{tracer}_mask_for_review.nii.gz", reviewed_path)
        mask_img = io.read_image(reviewed_path)
        vml = io.voxel_volume_ml(mask_img)
        labels = lesions.label_lesions(
            io.to_array(mask_img), vml, lc["connectivity"], lc.get("min_volume_ml_reviewed", 0.0)
        )
        io.write_image(io.from_array(labels.astype(np.uint32), mask_img), case.labels(tracer))
        lesions.lesion_table(labels, vml).to_csv(case.lesion_table(tracer), index=False)
        auto = io.to_array(io.read_image(case.auto_labels(tracer)))
        stats[tracer] = review.segmentation_corrections(auto, labels)
    _update_corrections(case, {"segmentation": stats})
    return stats


# 3. registration ---------------------------------------------------------

def register(case: CasePaths, cfg: dict) -> dict:
    from . import registration

    rc = cfg["registration"]
    record = registration.register_ct(
        fixed_ct=case.ct("psma"),
        moving_ct=case.ct("fdg"),
        out_dir=case.reg_dir,
        linear_transform=rc["linear_transform"],
        syn_iterations=rc["syn_iterations"],
        syn_metric=rc["syn_metric"],
        syn_sampling=rc["syn_sampling"],
        random_seed=rc.get("random_seed", 42),
    )
    registration.transform_labels(
        moving_labels=case.labels("fdg"),
        fixed_reference=case.pet("psma"),
        transforms=record["fwdtransforms"],
        out_path=case.fdg_labels_in_psma,
        interpolator=rc["label_interpolator"],
    )
    return record


# 4. lesion matching ---------------------------------------------------------

def match(case: CasePaths, cfg: dict) -> pd.DataFrame:
    psma = io.to_array(io.read_image(case.labels("psma")))
    fdg_in_psma = io.to_array(io.read_image(case.fdg_labels_in_psma))
    proposed = matching.propose_matches(psma, fdg_in_psma, cfg["matching"]["overlap_fraction"])
    case.matches_auto.parent.mkdir(parents=True, exist_ok=True)
    proposed.to_csv(case.matches_auto, index=False)
    if not case.matches_reviewed.exists():
        review.matches_for_review(proposed).to_csv(case.matches_reviewed, index=False)
    return proposed


def _lesion_ids(case: CasePaths, tracer: str) -> list[int]:
    return pd.read_csv(case.lesion_table(tracer))["lesion_id"].astype(int).tolist()


def phenotypes(case: CasePaths) -> pd.DataFrame:
    """Phenotypes from the reviewed matches; also counts matching corrections."""
    psma_ids, fdg_ids = _lesion_ids(case, "psma"), _lesion_ids(case, "fdg")
    auto = pd.read_csv(case.matches_auto)[["psma_id", "fdg_id"]]
    final = review.accepted_matches(pd.read_csv(case.matches_reviewed))
    ph = matching.assign_phenotypes(psma_ids, fdg_ids, final)
    ph.to_csv(case.phenotypes, index=False)
    stats = review.matching_corrections(psma_ids, fdg_ids, auto, final)
    stats.update(matching.phenotype_counts(ph))
    _update_corrections(case, {"matching": stats})
    return ph


# 5. anatomical assignment ---------------------------------------------------------

def assign_organs(case: CasePaths, cfg: dict) -> None:
    ac = cfg["anatomy"]
    for tracer in TRACERS:
        seg_path = case.organ_seg_dir(tracer) / "structures.nii.gz"
        if not seg_path.exists():
            anatomy.run_totalsegmentator(case.ct(tracer), seg_path, task=ac["task"], fast=ac["fast"])
        pet = io.read_image(case.pet(tracer))
        structures, names = anatomy.load_structures(seg_path, pet)
        labels = io.to_array(io.read_image(case.labels(tracer)))
        prov = anatomy.provisional_assignment(labels, structures, names, ac["groups"], ac["min_fraction"])
        prov.to_csv(case.organs_auto(tracer), index=False)
        if not case.organs_reviewed(tracer).exists():
            review.organs_for_review(prov).to_csv(case.organs_reviewed(tracer), index=False)


def _reviewed_organs(case: CasePaths, tracer: str) -> pd.DataFrame:
    df = pd.read_csv(case.organs_reviewed(tracer), keep_default_na=False)
    return df


# 6. features ---------------------------------------------------------

def compute_features(case: CasePaths, cfg: dict) -> dict:
    ph = phenotypes(case)
    images, organs, lesion_rows = {}, {}, []
    organ_stats = {}
    for tracer in TRACERS:
        pet = io.read_image(case.pet(tracer))
        labels_img = io.read_image(case.labels(tracer))
        images[tracer] = {
            "suv": io.to_array(pet).astype(np.float64),
            "labels": io.to_array(labels_img),
            "voxel_volume_ml": io.voxel_volume_ml(pet),
        }
        org = _reviewed_organs(case, tracer) if case.organs_reviewed(tracer).exists() else None
        if org is not None:
            organs[tracer] = org
            organ_stats[tracer] = review.organ_corrections(org)
        lesion_rows.append(
            features.lesion_features(tracer, images[tracer]["suv"], images[tracer]["labels"],
                                     images[tracer]["voxel_volume_ml"], ph, org)
        )
    case.lesion_features.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(lesion_rows, ignore_index=True).to_csv(case.lesion_features, index=False)
    row = features.patient_features(
        case.case_id, images, ph, organs if len(organs) == 2 else None,
        organ_groups=cfg["features"]["organ_groups"],
    )
    pd.DataFrame([row]).to_csv(case.patient_features, index=False)
    if organ_stats:
        _update_corrections(case, {"anatomy": organ_stats})
    return row


def _update_corrections(case: CasePaths, update: dict) -> None:
    path = case.corrections
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text()) if path.exists() else {}
    data.update(update)
    path.write_text(json.dumps(data, indent=2))


# cohort ---------------------------------------------------------

def collect(output_root: str | Path, case_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Combine patient features and correction counts of all cases."""
    output_root = Path(output_root)
    feats, corr, les = [], [], []
    for cid in case_ids:
        c = CasePaths(cid, Path("."), output_root)
        if c.patient_features.exists():
            feats.append(pd.read_csv(c.patient_features))
        if c.lesion_features.exists():
            les.append(pd.read_csv(c.lesion_features).assign(case_id=cid))
        if c.corrections.exists():
            data = json.loads(c.corrections.read_text())
            flat = {"case_id": cid}
            for step, per in data.items():
                for key, val in per.items():
                    if isinstance(val, dict):
                        for k, v in val.items():
                            flat[f"{step}_{key}_{k}"] = v
                    else:
                        flat[f"{step}_{key}"] = val
            corr.append(flat)
    feat_df = pd.concat(feats, ignore_index=True) if feats else pd.DataFrame()
    corr_df = pd.DataFrame(corr)
    feat_df.to_csv(output_root / "cohort_patient_features.csv", index=False)
    if les:
        pd.concat(les, ignore_index=True).to_csv(output_root / "cohort_lesion_features.csv", index=False)
    corr_df.to_csv(output_root / "cohort_corrections.csv", index=False)
    return feat_df, corr_df
