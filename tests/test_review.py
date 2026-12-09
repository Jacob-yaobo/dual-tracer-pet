import numpy as np
import pandas as pd

from dualtracer.review import matching_corrections, organ_corrections, segmentation_corrections


def test_segmentation_corrections():
    auto = np.array([1, 1, 2, 3, 0, 0])
    reviewed = np.array([1, 1, 0, 2, 0, 3])   # lesion 2 deleted, one lesion added
    s = segmentation_corrections(auto, reviewed)
    assert s == {"automatic": 3, "deleted": 1, "added": 1, "final": 3}
    assert s["automatic"] - s["deleted"] + s["added"] == s["final"]


def test_matching_corrections():
    auto = pd.DataFrame({"psma_id": [1, 2], "fdg_id": [10, 11]})
    final = pd.DataFrame({"psma_id": [1, 3], "fdg_id": [10, 12]})  # (2,11) rejected, (3,12) added
    s = matching_corrections([1, 2, 3], [10, 11, 12], auto, final)
    assert s == {"automatic": 2, "rejected": 1, "added": 1, "final": 2}


def test_organ_corrections():
    df = pd.DataFrame({"lesion_id": [1, 2, 3], "organ_provisional": ["bone", "liver", "unassigned"],
                       "organ": ["bone", "bone", "lymph_node"]})
    assert organ_corrections(df) == {"lesions": 3, "provisional": 2, "provisional_corrected": 1,
                                     "assigned_by_physician": 1}
