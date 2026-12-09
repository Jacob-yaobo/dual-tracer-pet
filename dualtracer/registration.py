"""Whole-body CT-to-CT registration of the FDG examination to the PSMA examination.

The PSMA CT is the fixed image and the FDG CT the moving image. Registration
runs rigid, affine and symmetric-normalization (SyN) stages with Mattes mutual
information. The resulting
transformation is applied only to the FDG lesion label map (nearest-neighbor
interpolation); PET images are not resampled for measurement.
"""

from __future__ import annotations

import json
from pathlib import Path


def _ants():
    try:
        import ants  # antspyx
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Registration requires antspyx: pip install antspyx") from exc
    return ants


def register_ct(
    fixed_ct: str | Path,
    moving_ct: str | Path,
    out_dir: str | Path,
    linear_transform: str = "antsRegistrationSyN[a]",
    syn_iterations: tuple = (100, 70, 50, 20),
    syn_metric: str = "mattes",
    syn_sampling: int = 32,
    random_seed: int = 42,
) -> dict:
    """Register ``moving_ct`` (FDG CT) to ``fixed_ct`` (PSMA CT).

    Stage 1-2: rigid and affine registration with the antsRegistrationSyN
    defaults (Mattes mutual information, 32 bins; 1000x500x250x100 iterations;
    shrink factors 8x4x2x1; smoothing 3x2x1x0 voxels).
    Stage 3: SyN, initialized with the affine result (Mattes mutual information,
    32 bins; 100x70x50x20 iterations; shrink factors 8x4x2x1; smoothing 3x2x1x0
    voxels; SyN[0.2,3,0]).
    The forward transforms are returned and written to ``transforms.json``.
    """
    ants = _ants()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fixed = ants.image_read(str(fixed_ct))
    moving = ants.image_read(str(moving_ct))
    linear = ants.registration(
        fixed=fixed,
        moving=moving,
        type_of_transform=linear_transform,
        outprefix=str(out_dir / "linear_"),
        random_seed=random_seed,
    )
    reg = ants.registration(
        fixed=fixed,
        moving=moving,
        type_of_transform="SyNOnly",
        initial_transform=linear["fwdtransforms"][0],
        reg_iterations=tuple(syn_iterations),
        syn_metric=syn_metric,
        syn_sampling=syn_sampling,
        grad_step=0.2,
        flow_sigma=3,
        total_sigma=0,
        outprefix=str(out_dir / "fdg_to_psma_"),
        random_seed=random_seed,
    )
    ants.image_write(reg["warpedmovout"], str(out_dir / "fdg_ct_in_psma.nii.gz"))
    record = {
        "fixed": str(fixed_ct),
        "moving": str(moving_ct),
        "stages": ["rigid", "affine", "syn"],
        "linear_transform": linear_transform,
        "syn_iterations": list(syn_iterations),
        "syn_metric": syn_metric,
        "fwdtransforms": list(reg["fwdtransforms"]),
        "invtransforms": list(reg["invtransforms"]),
    }
    (out_dir / "transforms.json").write_text(json.dumps(record, indent=2))
    return record


def transform_labels(
    moving_labels: str | Path,
    fixed_reference: str | Path,
    transforms: list[str],
    out_path: str | Path,
    interpolator: str = "nearestNeighbor",
) -> Path:
    """Apply forward transforms to a label map, resampling onto ``fixed_reference``."""
    ants = _ants()
    labels = ants.image_read(str(moving_labels))
    reference = ants.image_read(str(fixed_reference))
    warped = ants.apply_transforms(
        fixed=reference,
        moving=labels,
        transformlist=transforms,
        interpolator=interpolator,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ants.image_write(warped.astype("uint32"), str(out_path))
    return out_path
