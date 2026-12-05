"""Run the reproducible confirmatory study or individual workflow stages."""

import argparse
from pathlib import Path

from .benchmarks import FAMILIES, public_corpus
from .report import report
from .study import PROFILES, evaluate_stage, freeze_stage, run_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    parser.add_argument("--stage", choices=("all", "development", "heldout", "freeze-heldout",
                                           "evaluate-heldout", "report", "public-data"), default="all")
    parser.add_argument("--output-dir", type=Path, default=Path("results/confirmatory"))
    parser.add_argument("--development-dir", type=Path)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--freeze-sha")
    parser.add_argument("--family", choices=FAMILIES, action="append")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("The shard index must be between zero and the shard count minus one.")
    if args.stage not in {"heldout", "freeze-heldout"} and (args.shards != 1 or args.shard != 0):
        parser.error("Only held-out evaluation is sharded.")
    families = tuple(args.family) if args.family else FAMILIES
    output = args.output_dir
    if args.stage == "public-data":
        dataset, _, _ = public_corpus()
        print(f"Verified {dataset.total_steps} public transitions from {dataset.total_episodes} episodes.")
    elif args.stage == "development":
        run_stage(output, args.profile, "development", families)
    elif args.stage in {"heldout", "freeze-heldout"}:
        if args.development_dir is None:
            parser.error("Held-out evaluation requires --development-dir.")
        stage = freeze_stage if args.stage == "freeze-heldout" else run_stage
        stage(output, args.profile, "heldout", families, args.shard, args.shards, args.development_dir)
    elif args.stage == "evaluate-heldout":
        if not args.freeze_sha:
            parser.error("Explicit evaluation requires the frozen manifest's SHA-256 via --freeze-sha.")
        evaluate_stage(output, args.profile, "heldout", args.freeze_sha)
    elif args.stage == "report":
        if args.input_dir is None:
            parser.error("Reporting requires --input-dir with held-out workflow artifacts.")
        manifests = [path.parent for path in args.input_dir.rglob("manifest.json")]
        report(output, manifests, args.profile)
    else:
        development, heldout = output / "development", output / "heldout"
        run_stage(development, args.profile, "development", families)
        run_stage(heldout, args.profile, "heldout", families, development_dir=development)
        report(output / "report", [heldout], args.profile)


if __name__ == "__main__":
    main()
