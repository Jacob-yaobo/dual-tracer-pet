"""Partition a binary lesion mask into individual lesions (connected components)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

_STRUCTURES = {
    6: ndimage.generate_binary_structure(3, 1),
    18: ndimage.generate_binary_structure(3, 2),
    26: ndimage.generate_binary_structure(3, 3),
}


def label_lesions(
    mask: np.ndarray,
    voxel_volume_ml: float,
    connectivity: int = 26,
    min_volume_ml: float = 0.0,
) -> np.ndarray:
    """Label connected components of ``mask``.

    Components with a volume below ``min_volume_ml`` are removed. Labels are
    consecutive integers starting at 1, ordered by decreasing volume.
    """
    if connectivity not in _STRUCTURES:
        raise ValueError("connectivity must be 6, 18 or 26")
    labels, n = ndimage.label(mask > 0, structure=_STRUCTURES[connectivity])
    if n == 0:
        return labels.astype(np.int32)
    counts = np.bincount(labels.ravel())[1:]
    volumes = counts * voxel_volume_ml
    keep = np.flatnonzero(volumes >= min_volume_ml) + 1
    keep = keep[np.argsort(-counts[keep - 1], kind="stable")]
    lut = np.zeros(n + 1, dtype=np.int32)
    lut[keep] = np.arange(1, len(keep) + 1, dtype=np.int32)
    return lut[labels]


def lesion_table(labels: np.ndarray, voxel_volume_ml: float) -> pd.DataFrame:
    """One row per lesion: id, voxel count, volume and centroid (voxel index, z/y/x)."""
    ids = np.unique(labels)
    ids = ids[ids > 0]
    if len(ids) == 0:
        return pd.DataFrame(columns=["lesion_id", "n_voxels", "volume_ml", "centroid_z", "centroid_y", "centroid_x"])
    counts = ndimage.sum_labels(np.ones_like(labels), labels, ids)
    centroids = ndimage.center_of_mass(np.ones_like(labels), labels, ids)
    cz, cy, cx = zip(*centroids)
    return pd.DataFrame(
        {
            "lesion_id": ids.astype(int),
            "n_voxels": np.asarray(counts, dtype=int),
            "volume_ml": np.asarray(counts) * voxel_volume_ml,
            "centroid_z": cz,
            "centroid_y": cy,
            "centroid_x": cx,
        }
    )
