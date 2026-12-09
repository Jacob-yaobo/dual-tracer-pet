import numpy as np
import pytest
import SimpleITK as sitk

from helpers import ball

ants = pytest.importorskip("ants")

from dualtracer.matching import propose_matches  # noqa: E402
from dualtracer.registration import register_ct, transform_labels  # noqa: E402


def _write(arr, path):
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((2.0, 2.0, 2.0))
    sitk.WriteImage(img, str(path))


def test_registration_recovers_shift_and_enables_matching(tmp_path):
    shape = (48, 48, 48)
    body_f = ball(shape, (24, 24, 24), 14) * 100.0 + ball(shape, (24, 24, 10), 5) * 300.0
    body_m = ball(shape, (30, 18, 27), 14) * 100.0 + ball(shape, (30, 18, 13), 5) * 300.0
    _write(body_f.astype(np.float32), tmp_path / "psma_ct.nii.gz")
    _write(body_m.astype(np.float32), tmp_path / "fdg_ct.nii.gz")
    psma_lab = ball(shape, (24, 24, 30), 3).astype(np.uint32)
    fdg_lab = ball(shape, (30, 18, 33), 3).astype(np.uint32)  # same lesion, shifted with the body
    _write(psma_lab, tmp_path / "psma_labels.nii.gz")
    _write(fdg_lab, tmp_path / "fdg_labels.nii.gz")

    rec = register_ct(tmp_path / "psma_ct.nii.gz", tmp_path / "fdg_ct.nii.gz", tmp_path / "reg",
                      syn_iterations=(20, 10, 0))
    assert len(rec["fwdtransforms"]) == 2
    out = transform_labels(tmp_path / "fdg_labels.nii.gz", tmp_path / "psma_ct.nii.gz",
                           rec["fwdtransforms"], tmp_path / "fdg_in_psma.nii.gz")
    warped = sitk.GetArrayFromImage(sitk.ReadImage(str(out)))
    assert set(np.unique(warped)) <= {0, 1}            # nearest neighbor keeps labels
    assert propose_matches(psma_lab.astype(int), fdg_lab.astype(int)).empty
    assert len(propose_matches(psma_lab.astype(int), warped.astype(int))) == 1
