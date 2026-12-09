import numpy as np

from dualtracer.lesions import label_lesions, lesion_table
from helpers import box


def test_26_connectivity_joins_diagonal_voxels():
    m = np.zeros((5, 5, 5), bool)
    m[1, 1, 1] = True
    m[2, 2, 2] = True
    assert label_lesions(m, 1.0, connectivity=26).max() == 1
    assert label_lesions(m, 1.0, connectivity=6).max() == 2


def test_minimum_volume_filter():
    shape = (20, 20, 20)
    m = box(shape, 0, 5, 0, 5, 0, 5) | box(shape, 10, 11, 10, 11, 10, 11)  # 125 and 1 voxels
    vml = 0.001  # 1 mm^3 voxels -> 0.125 mL and 0.001 mL
    labels = label_lesions(m, vml, connectivity=26, min_volume_ml=0.1)
    assert labels.max() == 1
    assert (labels == 1).sum() == 125
    # a component exactly at the limit is kept
    labels = label_lesions(box(shape, 0, 4, 0, 5, 0, 5), vml, min_volume_ml=0.1)
    assert labels.max() == 1


def test_labels_ordered_by_volume_and_table():
    shape = (20, 20, 20)
    m = box(shape, 0, 2, 0, 2, 0, 2) | box(shape, 10, 14, 10, 14, 10, 14)
    labels = label_lesions(m, 1.0)
    t = lesion_table(labels, 1.0)
    assert list(t["n_voxels"]) == [64, 8]
    assert list(t["lesion_id"]) == [1, 2]
