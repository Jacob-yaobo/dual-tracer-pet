"""Image I/O, SUV conversion and the per-case directory layout."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import SimpleITK as sitk

TRACERS = ("psma", "fdg")


def read_image(path: str | Path) -> sitk.Image:
    return sitk.ReadImage(str(path))


def write_image(image: sitk.Image, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(path), useCompression=True)


def to_array(image: sitk.Image) -> np.ndarray:
    """Return the voxel array in (z, y, x) order."""
    return sitk.GetArrayFromImage(image)


def from_array(array: np.ndarray, reference: sitk.Image) -> sitk.Image:
    image = sitk.GetImageFromArray(array)
    image.CopyInformation(reference)
    return image


def voxel_volume_ml(image: sitk.Image) -> float:
    sx, sy, sz = image.GetSpacing()
    return float(sx * sy * sz) / 1000.0


def resample_to_reference(image: sitk.Image, reference: sitk.Image, is_label: bool) -> sitk.Image:
    interpolator = sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear
    return sitk.Resample(image, reference, sitk.Transform(), interpolator, 0, image.GetPixelID())


def suv_body_weight(
    activity_bqml: sitk.Image,
    injected_dose_bq: float,
    body_weight_kg: float,
    injection_time: datetime | None = None,
    acquisition_time: datetime | None = None,
    half_life_s: float | None = None,
) -> sitk.Image:
    """Convert decay-corrected activity concentration (Bq/mL) to body-weight SUV.

    If injection time, acquisition time and half-life are given, the injected dose is
    decay-corrected to the acquisition start time.
    """
    dose = float(injected_dose_bq)
    if injection_time and acquisition_time and half_life_s:
        dt = (acquisition_time - injection_time).total_seconds()
        dose *= 0.5 ** (dt / half_life_s)
    factor = (body_weight_kg * 1000.0) / dose
    suv = sitk.Cast(activity_bqml, sitk.sitkFloat32) * factor
    return suv


@dataclass
class CasePaths:
    """File layout of one patient.

    Input:   <input_root>/<case_id>/{psma,fdg}/{pet,ct}.nii.gz  (PET in SUVbw)
    Output:  <output_root>/<case_id>/...
    """

    case_id: str
    input_root: Path
    output_root: Path

    def pet(self, tracer: str) -> Path:
        return self.input_root / self.case_id / tracer / "pet.nii.gz"

    def ct(self, tracer: str) -> Path:
        return self.input_root / self.case_id / tracer / "ct.nii.gz"

    @property
    def out(self) -> Path:
        return self.output_root / self.case_id

    # segmentation
    def auto_mask(self, tracer: str) -> Path:
        return self.out / tracer / "mask_auto.nii.gz"

    def auto_labels(self, tracer: str) -> Path:
        return self.out / tracer / "lesion_labels_auto.nii.gz"

    def reviewed_mask(self, tracer: str) -> Path:
        return self.out / "review" / f"{tracer}_mask_reviewed.nii.gz"

    def labels(self, tracer: str) -> Path:
        return self.out / tracer / "lesion_labels.nii.gz"

    def lesion_table(self, tracer: str) -> Path:
        return self.out / tracer / "lesions.csv"

    # registration
    @property
    def reg_dir(self) -> Path:
        return self.out / "registration"

    @property
    def fdg_labels_in_psma(self) -> Path:
        return self.reg_dir / "fdg_labels_in_psma.nii.gz"

    # matching
    @property
    def matches_auto(self) -> Path:
        return self.out / "matching" / "matches_auto.csv"

    @property
    def matches_reviewed(self) -> Path:
        return self.out / "review" / "matches_reviewed.csv"

    @property
    def phenotypes(self) -> Path:
        return self.out / "matching" / "phenotypes.csv"

    # anatomy
    def organ_seg_dir(self, tracer: str) -> Path:
        return self.out / tracer / "totalsegmentator"

    def organs_auto(self, tracer: str) -> Path:
        return self.out / tracer / "organs_auto.csv"

    def organs_reviewed(self, tracer: str) -> Path:
        return self.out / "review" / f"{tracer}_organs_reviewed.csv"

    # outputs
    @property
    def corrections(self) -> Path:
        return self.out / "review" / "corrections.json"

    @property
    def lesion_features(self) -> Path:
        return self.out / "features" / "lesion_features.csv"

    @property
    def patient_features(self) -> Path:
        return self.out / "features" / "patient_features.csv"
