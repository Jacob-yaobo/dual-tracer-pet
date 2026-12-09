from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .. import io
from .base import Segmenter


class NnUNetSegmenter(Segmenter):
    """Runs a user-supplied, PET-only nnU-Net v2 model per tracer.

    The trained models must be available under ``$nnUNet_results``. Inference uses
    the given configuration (default ``3d_fullres``), the model trained on the
    full training set (fold ``all``) and no test-time augmentation.
    """

    def __init__(
        self,
        datasets: dict[str, str],
        configuration: str = "3d_fullres",
        folds: str = "all",
        disable_tta: bool = True,
        trainer: str = "nnUNetTrainer",
        plans: str = "nnUNetPlans",
    ):
        self.datasets = datasets
        self.configuration = configuration
        self.folds = str(folds)
        self.disable_tta = disable_tta
        self.trainer = trainer
        self.plans = plans

    def command(self, in_dir: Path, out_dir: Path, tracer: str) -> list[str]:
        if not self.datasets.get(tracer):
            raise ValueError(f"no nnU-Net dataset configured for tracer '{tracer}'")
        cmd = [
            "nnUNetv2_predict",
            "-i", str(in_dir),
            "-o", str(out_dir),
            "-d", str(self.datasets[tracer]),
            "-c", self.configuration,
            "-f", *self.folds.split(),
            "-tr", self.trainer,
            "-p", self.plans,
        ]
        if self.disable_tta:
            cmd.append("--disable_tta")
        return cmd

    def segment(self, pet_path: Path, tracer: str, out_path: Path) -> Path:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            in_dir, out_dir = tmp / "in", tmp / "out"
            in_dir.mkdir()
            shutil.copy(pet_path, in_dir / "case_0000.nii.gz")
            subprocess.run(self.command(in_dir, out_dir, tracer), check=True)
            pred = io.read_image(out_dir / "case.nii.gz")
            pet = io.read_image(pet_path)
            binary = io.from_array((io.to_array(pred) > 0).astype(np.uint8), pet)
            io.write_image(binary, out_path)
        return Path(out_path)
