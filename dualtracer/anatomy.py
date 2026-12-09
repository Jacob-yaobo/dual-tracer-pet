"""Provisional anatomical assignment of lesions with TotalSegmentator.

The CT of each examination is segmented with TotalSegmentator (task ``total``,
117 structures) and the multilabel mask is resampled to the PET grid. A lesion
receives a provisional structure label when more than ``min_fraction`` of its
voxels lie within one structure. Structures are then grouped for analysis
(bone, liver, lung); lesions without a provisional label, including lymph node
lesions, are classified during physician review.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

from . import io

UNASSIGNED = "unassigned"


def run_totalsegmentator(ct_path: str | Path, out_path: str | Path, task: str = "total", fast: bool = False) -> Path:
    """Run TotalSegmentator and write one multilabel NIfTI file plus its label names."""
    try:
        import nibabel as nib
        from totalsegmentator.python_api import totalsegmentator
        from totalsegmentator.map_to_binary import class_map
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Anatomical assignment requires TotalSegmentator: pip install TotalSegmentator") from exc
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = totalsegmentator(nib.load(str(ct_path)), None, ml=True, task=task, fast=fast)
    nib.save(img, str(out_path))
    names = pd.DataFrame(sorted(class_map[task].items()), columns=["label", "structure"])
    names.to_csv(out_path.with_name("structures.csv"), index=False)
    return out_path


def load_structures(multilabel_path: str | Path, pet: sitk.Image) -> tuple[np.ndarray, dict[int, str]]:
    """Resample the multilabel mask to the PET grid and return it with the label names."""
    multilabel_path = Path(multilabel_path)
    seg = io.resample_to_reference(io.read_image(multilabel_path), pet, is_label=True)
    names = pd.read_csv(multilabel_path.with_name("structures.csv"))
    return io.to_array(seg).astype(np.int32), dict(zip(names["label"].astype(int), names["structure"]))


def group_of(structure: str, groups: dict[str, list[str]]) -> str:
    """Map a TotalSegmentator structure name to an analysis group (or the structure itself)."""
    for group, patterns in groups.items():
        if any(structure == p or structure.startswith(p) for p in patterns):
            return group
    return structure


def provisional_assignment(
    lesion_labels: np.ndarray,
    structures: np.ndarray,
    structure_names: dict[int, str],
    groups: dict[str, list[str]],
    min_fraction: float = 0.5,
) -> pd.DataFrame:
    """Provisional structure and group label for every lesion."""
    ids = np.unique(lesion_labels)
    ids = ids[ids > 0]
    rows = []
    for lid in ids:
        inside = structures[lesion_labels == lid]
        n = inside.size
        values, counts = np.unique(inside[inside > 0], return_counts=True)
        structure, fraction = UNASSIGNED, 0.0
        if len(values):
            k = int(np.argmax(counts))
            fraction = counts[k] / n
            if fraction > min_fraction:
                structure = structure_names.get(int(values[k]), str(int(values[k])))
        group = group_of(structure, groups) if structure != UNASSIGNED else UNASSIGNED
        rows.append((int(lid), structure, float(fraction), group))
    return pd.DataFrame(rows, columns=["lesion_id", "structure", "fraction", "organ_provisional"])
