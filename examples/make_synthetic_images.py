"""Create a small synthetic image dataset for trying out the pipeline.

Each case has a PSMA and an FDG examination (PET in SUV and CT) and lesion
masks. The FDG examination is shifted relative to the PSMA examination, so
registration is needed before lesions can be matched.

    python examples/make_synthetic_images.py --out demo
    dualtracer segment   --input demo/images --output demo/out --masks demo/masks
    dualtracer partition --input demo/images --output demo/out
    dualtracer partition-reviewed --input demo/images --output demo/out
    dualtracer register  --input demo/images --output demo/out
    dualtracer match     --input demo/images --output demo/out
    dualtracer features  --input demo/images --output demo/out
    dualtracer collect   --input demo/images --output demo/out
"""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk

SHAPE = (64, 64, 64)
SPACING = (4.0, 4.0, 4.0)


def _ball(center, radius):
    z, y, x = np.ogrid[: SHAPE[0], : SHAPE[1], : SHAPE[2]]
    return (z - center[0]) ** 2 + (y - center[1]) ** 2 + (x - center[2]) ** 2 <= radius**2


def _write(arr, path):
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing(SPACING)
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(path), useCompression=True)


def make_case(root: Path, case_id: str, rng: np.random.Generator) -> None:
    shift = rng.integers(-4, 5, size=3)
    lesions = [((rng.integers(20, 44, 3)), int(rng.integers(2, 5))) for _ in range(6)]
    on_psma = rng.random(6) < 0.8
    on_fdg = rng.random(6) < 0.6
    for tracer, offset, present in (("psma", np.zeros(3, int), on_psma), ("fdg", shift, on_fdg)):
        body = _ball(np.array([32, 32, 32]) + offset, 26)
        spine = _ball(np.array([32, 44, 32]) + offset, 6)
        ct = np.where(body, 40.0, -1000.0) + np.where(spine, 700.0, 0.0)
        mask = np.zeros(SHAPE, bool)
        for (center, radius), keep in zip(lesions, present):
            if keep:
                mask |= _ball(center + offset, radius)
        pet = np.where(body, 1.0, 0.0) + np.where(mask, rng.uniform(4, 15), 0.0)
        _write(ct.astype(np.float32), root / "images" / case_id / tracer / "ct.nii.gz")
        _write(pet.astype(np.float32), root / "images" / case_id / tracer / "pet.nii.gz")
        _write(mask.astype(np.uint8), root / "masks" / case_id / tracer / "mask.nii.gz")


def main(out: Path, n_cases: int = 3, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    for i in range(n_cases):
        make_case(out, f"case{i + 1:02d}", rng)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("demo"))
    ap.add_argument("--cases", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.out, a.cases, a.seed)
