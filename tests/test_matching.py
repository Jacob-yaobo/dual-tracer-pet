import numpy as np
import pandas as pd

from dualtracer.matching import assign_phenotypes, overlap_table, phenotype_counts, propose_matches
from helpers import box

SHAPE = (10, 10, 40)


def test_overlap_threshold_is_relative_to_smaller_lesion():
    psma = np.zeros(SHAPE, int)
    fdg = np.zeros(SHAPE, int)
    psma[box(SHAPE, 0, 10, 0, 10, 0, 10)] = 1          # 1000 voxels
    fdg[box(SHAPE, 0, 10, 0, 10, 9, 19)] = 1           # 1000 voxels, overlap 100 = 10%
    assert propose_matches(psma, fdg, 0.10).empty      # must exceed 10%
    fdg[:] = 0
    fdg[box(SHAPE, 0, 10, 0, 10, 8, 18)] = 1           # overlap 200 = 20%
    m = propose_matches(psma, fdg, 0.10)
    assert len(m) == 1 and abs(m.loc[0, "overlap_fraction"] - 0.2) < 1e-9


def test_small_lesion_inside_large_lesion_matches():
    psma = np.zeros(SHAPE, int)
    fdg = np.zeros(SHAPE, int)
    psma[box(SHAPE, 0, 10, 0, 10, 0, 30)] = 1          # 3000 voxels
    fdg[box(SHAPE, 0, 2, 0, 2, 0, 2)] = 1              # 8 voxels, fully inside
    t = overlap_table(psma, fdg)
    assert t.loc[0, "overlap_fraction"] == 1.0
    assert len(propose_matches(psma, fdg)) == 1


def test_one_to_many_and_indirect_matches_merge():
    matches = pd.DataFrame({"psma_id": [1, 1, 2], "fdg_id": [10, 11, 11]})
    ph = assign_phenotypes([1, 2, 3], [10, 11, 12], matches)
    conc = ph[ph["phenotype"] == "concordant"]
    assert conc["concordant_id"].nunique() == 1
    assert set(conc["lesion_id"]) == {1, 2, 10, 11}
    assert ph.set_index(["tracer", "lesion_id"]).loc[("psma", 3), "phenotype"] == "psma_only"
    assert ph.set_index(["tracer", "lesion_id"]).loc[("fdg", 12), "phenotype"] == "fdg_only"
    assert phenotype_counts(ph) == {"concordant": 1, "psma_only": 1, "fdg_only": 1}


def test_separate_pairs_stay_separate():
    matches = pd.DataFrame({"psma_id": [1, 2], "fdg_id": [10, 11]})
    ph = assign_phenotypes([1, 2], [10, 11], matches)
    assert ph["concordant_id"].nunique() == 2
