from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import io
from .base import Segmenter


class PrecomputedSegmenter(Segmenter):
    """Uses existing masks: ``<mask_root>/<case_id>/<tracer>/mask.nii.gz``."""

    def __init__(self, mask_root: str | Path):
        self.mask_root = Path(mask_root)

    def segment(self, pet_path: Path, tracer: str, out_path: Path) -> Path:
        case_id = Path(pet_path).parent.parent.name
        src = self.mask_root / case_id / tracer / "mask.nii.gz"
        if not src.exists():
            raise FileNotFoundError(src)
        mask = io.read_image(src)
        pet = io.read_image(pet_path)
        if mask.GetSize() != pet.GetSize():
            mask = io.resample_to_reference(mask, pet, is_label=True)
        binary = io.from_array((io.to_array(mask) > 0).astype(np.uint8), pet)
        io.write_image(binary, out_path)
        return Path(out_path)
