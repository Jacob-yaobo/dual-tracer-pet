import numpy as np
import pandas as pd
import pytest

from dualtracer.features import measure, patient_features, pet_parameter_names
from dualtracer.matching import assign_phenotypes


def test_measure():
    suv = np.array([1.0, 2.0, 3.0, 10.0])
    mask = np.array([True, True, True, False])
    m = measure(suv, mask, 0.5, "fdg")
    assert m == {"mtv": 1.5, "suvmax": 3.0, "suvmean": 2.0, "tlg": 3.0}
    assert measure(suv, np.zeros(4, bool), 0.5, "psma") == {"mtv": 0.0, "suvmax": 0.0, "suvmean": 0.0, "tlp": 0.0}


def test_24_parameters_and_pooling():
    assert len(pet_parameter_names()) == 24
    psma_labels = np.array([1, 1, 2, 0])
    psma_suv = np.array([4.0, 6.0, 20.0, 1.0])
    fdg_labels = np.array([5, 0, 6, 6])
    fdg_suv = np.array([3.0, 1.0, 2.0, 4.0])
    ph = assign_phenotypes([1, 2], [5, 6], pd.DataFrame({"psma_id": [1], "fdg_id": [5]}))
    images = {"psma": {"suv": psma_suv, "labels": psma_labels, "voxel_volume_ml": 1.0},
              "fdg": {"suv": fdg_suv, "labels": fdg_labels, "voxel_volume_ml": 1.0}}
    organs = {"psma": pd.DataFrame({"lesion_id": [1, 2], "organ": ["bone", "liver"]}),
              "fdg": pd.DataFrame({"lesion_id": [5, 6], "organ": ["bone", "lymph_node"]})}
    f = patient_features("c1", images, ph, organs)
    assert all(n in f for n in pet_parameter_names())
    assert f["psma_total_mtv"] == 3.0
    assert f["psma_total_suvmean"] == pytest.approx(10.0)       # pooled voxels, not mean of lesion means
    assert f["psma_concordant_suvmax"] == 6.0
    assert f["psma_only_mtv"] == 1.0
    assert f["fdg_only_tlg"] == pytest.approx(2 * 3.0)
    assert f["fdg_lymph_node_mtv"] == 2.0
    assert f["mismatch"] == 1
    assert f["visceral_metastasis"] == 1
