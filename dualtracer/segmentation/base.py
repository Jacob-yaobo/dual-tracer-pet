from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class Segmenter(ABC):
    """Produces a binary lesion mask on the PET grid from a PET image (SUVbw)."""

    @abstractmethod
    def segment(self, pet_path: Path, tracer: str, out_path: Path) -> Path:
        """Write the binary lesion mask for ``pet_path`` to ``out_path`` and return it."""
