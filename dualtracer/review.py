"""Physician review: export of automated results and count of manual corrections.

Review takes place in three steps:

1. Segmentation, after automated segmentation and before lesion matching.
   Physicians delete false-positive lesions and add missed lesions; lesion
   boundaries are not edited. The reviewed binary mask is saved as
   ``review/<tracer>_mask_reviewed.nii.gz``.
2. Lesion matching, after segmentation review. ``review/matches_reviewed.csv``
   starts as a copy of the automated matches with ``accepted = 1``; physicians set
   ``accepted = 0`` for incorrect matches and add rows for missed matches.
3. Anatomical assignment. ``review/<tracer>_organs_reviewed.csv`` starts with the
   provisional group; physicians confirm or correct it and fill in lesions
   without a provisional label (for example ``lymph_node``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .anatomy import UNASSIGNED
from .matching import assign_phenotypes


def segmentation_corrections(auto_labels: np.ndarray, reviewed_labels: np.ndarray) -> dict:
    """Count deleted and added lesions between automated and reviewed label maps.

    A deleted lesion is an automated lesion without any voxel in the reviewed
    mask; an added lesion is a reviewed lesion without any voxel in the
    automated mask.
    """
    auto_ids = np.unique(auto_labels)
    auto_ids = auto_ids[auto_ids > 0]
    rev_ids = np.unique(reviewed_labels)
    rev_ids = rev_ids[rev_ids > 0]
    kept_auto = np.unique(auto_labels[(auto_labels > 0) & (reviewed_labels > 0)])
    known_rev = np.unique(reviewed_labels[(auto_labels > 0) & (reviewed_labels > 0)])
    deleted = int(len(np.setdiff1d(auto_ids, kept_auto)))
    added = int(len(np.setdiff1d(rev_ids, known_rev)))
    return {
        "automatic": int(len(auto_ids)),
        "deleted": deleted,
        "added": added,
        "final": int(len(rev_ids)),
    }


def matches_for_review(auto_matches: pd.DataFrame) -> pd.DataFrame:
    out = auto_matches[["psma_id", "fdg_id", "overlap_fraction"]].copy()
    out["accepted"] = 1
    out["source"] = "automatic"
    return out


def accepted_matches(reviewed: pd.DataFrame) -> pd.DataFrame:
    return reviewed[reviewed["accepted"].astype(int) == 1][["psma_id", "fdg_id"]].astype(int).reset_index(drop=True)


def _groups(psma_ids, fdg_ids, matches: pd.DataFrame) -> dict[int, set]:
    ph = assign_phenotypes(psma_ids, fdg_ids, matches)
    conc = ph.dropna(subset=["concordant_id"])
    groups: dict[int, set] = {}
    for row in conc.itertuples(index=False):
        groups.setdefault(int(row.concordant_id), set()).add((row.tracer, int(row.lesion_id)))
    return groups


def _pairs(matches: pd.DataFrame) -> set:
    return {(int(r.psma_id), int(r.fdg_id)) for r in matches.itertuples(index=False)}


def matching_corrections(psma_ids, fdg_ids, auto_matches: pd.DataFrame, final_matches: pd.DataFrame) -> dict:
    """Count matching corrections in units of concordant lesions (after merging).

    An automatically proposed concordant lesion is rejected when none of its
    matched pairs is retained after review; a missed correspondence is a final
    concordant lesion none of whose matched pairs was proposed automatically.
    """
    auto_groups = _groups(psma_ids, fdg_ids, auto_matches)
    final_groups = _groups(psma_ids, fdg_ids, final_matches)
    auto_pairs, final_pairs = _pairs(auto_matches), _pairs(final_matches)

    def group_pairs(group: set, pairs: set) -> set:
        psma = {i for t, i in group if t == "psma"}
        fdg = {i for t, i in group if t == "fdg"}
        return {(p, f) for p, f in pairs if p in psma and f in fdg}

    rejected = sum(1 for g in auto_groups.values() if not (group_pairs(g, auto_pairs) & final_pairs))
    added = sum(1 for g in final_groups.values() if not (group_pairs(g, final_pairs) & auto_pairs))
    return {
        "automatic": len(auto_groups),
        "rejected": int(rejected),
        "added": int(added),
        "final": len(final_groups),
    }


def organs_for_review(provisional: pd.DataFrame) -> pd.DataFrame:
    out = provisional[["lesion_id", "structure", "organ_provisional"]].copy()
    out["organ"] = out["organ_provisional"].where(out["organ_provisional"] != UNASSIGNED, "")
    return out


def organ_corrections(reviewed: pd.DataFrame) -> dict:
    provisional = reviewed["organ_provisional"] != UNASSIGNED
    changed = provisional & (reviewed["organ"] != reviewed["organ_provisional"])
    return {
        "lesions": int(len(reviewed)),
        "provisional": int(provisional.sum()),
        "provisional_corrected": int(changed.sum()),
        "assigned_by_physician": int((~provisional).sum()),
    }
