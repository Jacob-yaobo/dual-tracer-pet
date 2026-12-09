"""Lesion segmentation interface.

Trained model weights are not part of this package. Provide either your own
nnU-Net v2 models (``NnUNetSegmenter``) or existing binary masks
(``PrecomputedSegmenter``), or implement ``Segmenter`` for another method.
"""

from .base import Segmenter
from .nnunet import NnUNetSegmenter
from .precomputed import PrecomputedSegmenter

__all__ = ["Segmenter", "NnUNetSegmenter", "PrecomputedSegmenter"]
