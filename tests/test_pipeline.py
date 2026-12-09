"""End-to-end run on synthetic images with precomputed masks (registration replaced by identity)."""

import numpy as np
import pandas as pd
import SimpleITK as sitk

from dualtracer import io, pipeline
from dualtracer.segmentation import PrecomputedSegmenter
from helpers import ball


def _write(arr, path, spacing=(2.0, 2.0, 2.0)):
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(spacing)
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(path))


def test_pipeline_without_registration(tmp_path):
    shape = (40, 40, 40)
    inp, out, masks = tmp_path / "in", tmp_path / "out", tmp_path / "masks"
    psma_mask = ball(shape, (10, 10, 10), 4) | ball(shape, (30, 30, 30), 4) | ball(shape, (5, 35, 5), 0.5)
    fdg_mask = ball(shape, (10, 10, 12), 4) | ball(shape, (30, 10, 10), 3)
    for tracer, m in (("psma", psma_mask), ("fdg", fdg_mask)):
        pet = np.where(m, 8.0, 1.0).astype(np.float32)
        _write(pet, inp / "c1" / tracer / "pet.nii.gz")
        _write(pet, inp / "c1" / tracer / "ct.nii.gz")
        _write(m.astype(np.uint8), masks / "c1" / tracer / "mask.nii.gz")

    cfg = pipeline.load_config()
    case = io.CasePaths("c1", inp, out)
    pipeline.segment(case, PrecomputedSegmenter(masks))
    pipeline.partition_automatic(case, cfg)
    seg = pipeline.partition_reviewed(case, cfg)
    assert seg["psma"]["automatic"] == 2          # single-voxel component (< 0.1 mL) removed
    # identity "registration"
    case.reg_dir.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(sitk.ReadImage(str(case.labels("fdg"))), str(case.fdg_labels_in_psma))
    proposed = pipeline.match(case, cfg)
    assert len(proposed) == 1
    for tracer in ("psma", "fdg"):
        ids = pd.read_csv(case.lesion_table(tracer))["lesion_id"]
        pd.DataFrame({"lesion_id": ids, "structure": "", "organ_provisional": "unassigned",
                      "organ": "bone"}).to_csv(case.organs_reviewed(tracer), index=False)
    row = pipeline.compute_features(case, cfg)
    assert row["n_concordant"] == 1 and row["n_psma_only"] == 1 and row["n_fdg_only"] == 1
    assert row["psma_total_suvmax"] == 8.0
    feats, corr = pipeline.collect(out, ["c1"])
    assert len(feats) == 1 and corr.loc[0, "matching_final"] == 1
