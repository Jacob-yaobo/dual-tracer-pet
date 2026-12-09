"""Command-line interface: ``dualtracer <step> --input ... --output ... --cases ...``."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import pipeline
from .io import CasePaths

STEPS = ["segment", "partition", "partition-reviewed", "register", "match", "assign-organs", "features", "run", "collect"]


def _cases(args) -> list[str]:
    if args.cases:
        return args.cases
    return sorted(p.name for p in Path(args.input).iterdir() if p.is_dir())


def _segmenter(args, cfg):
    from .segmentation import NnUNetSegmenter, PrecomputedSegmenter

    if args.masks:
        return PrecomputedSegmenter(args.masks)
    sc = cfg["segmentation"]
    return NnUNetSegmenter(
        datasets={"psma": sc["psma_dataset"], "fdg": sc["fdg_dataset"]},
        configuration=sc["configuration"],
        folds=sc["folds"],
        disable_tta=sc["disable_tta"],
        trainer=sc["trainer"],
        plans=sc["plans"],
    )


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="dualtracer", description=__doc__)
    parser.add_argument("step", choices=STEPS)
    parser.add_argument("--input", required=True, help="input root: <case_id>/{psma,fdg}/{pet,ct}.nii.gz")
    parser.add_argument("--output", required=True, help="output root")
    parser.add_argument("--cases", nargs="*", help="case ids (default: all folders in --input)")
    parser.add_argument("--config", help="YAML configuration (default: dualtracer/default_config.yaml)")
    parser.add_argument("--masks", help="use existing masks <masks>/<case_id>/<tracer>/mask.nii.gz instead of nnU-Net")
    args = parser.parse_args(argv)

    cfg = pipeline.load_config(args.config)
    case_ids = _cases(args)
    if args.step == "collect":
        pipeline.collect(args.output, case_ids)
        return
    for cid in case_ids:
        case = CasePaths(cid, Path(args.input), Path(args.output))
        if args.step in ("segment", "run"):
            pipeline.segment(case, _segmenter(args, cfg))
        if args.step in ("partition", "run"):
            pipeline.partition_automatic(case, cfg)
        if args.step in ("partition-reviewed", "run"):
            pipeline.partition_reviewed(case, cfg)
        if args.step in ("register", "run"):
            pipeline.register(case, cfg)
        if args.step in ("match", "run"):
            pipeline.match(case, cfg)
        if args.step in ("assign-organs", "run"):
            pipeline.assign_organs(case, cfg)
        if args.step in ("features", "run"):
            pipeline.compute_features(case, cfg)
        print(f"{cid}: {args.step} done")
    if args.step == "run":
        pipeline.collect(args.output, case_ids)


if __name__ == "__main__":
    main()
