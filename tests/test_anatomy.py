import numpy as np

from dualtracer.anatomy import group_of, provisional_assignment

GROUPS = {"bone": ["vertebrae_", "rib_"], "liver": ["liver"], "lung": ["lung_"]}


def test_group_of():
    assert group_of("vertebrae_L3", GROUPS) == "bone"
    assert group_of("lung_upper_lobe_left", GROUPS) == "lung"
    assert group_of("prostate", GROUPS) == "prostate"


def test_provisional_assignment_requires_more_than_half():
    lesions = np.array([1, 1, 1, 1, 2, 2, 2, 2])
    structures = np.array([5, 5, 5, 0, 5, 5, 0, 0])
    names = {5: "vertebrae_L1"}
    t = provisional_assignment(lesions, structures, names, GROUPS, 0.5).set_index("lesion_id")
    assert t.loc[1, "organ_provisional"] == "bone"        # 75%
    assert t.loc[2, "organ_provisional"] == "unassigned"  # exactly 50%
