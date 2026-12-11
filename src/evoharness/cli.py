"""Command-line interface for the offline reference lab."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evoharness.artifacts import ArtifactError
from evoharness.data import DatasetError, validate_all_data
from evoharness.errors import ExperimentError
from evoharness.experiment import run_ablation
from evoharness.heldout import run_heldout


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evoharness",
        description="Run deterministic, offline harness-evolution experiments.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "validate-data",
        help="validate fixed synthetic splits and report their hashes",
    )

    ablate = subparsers.add_parser(
        "ablate",
        help="run fixed, mutation, assurance, and single-surface conditions",
    )
    ablate.add_argument("--provider", choices=("replay",), required=True)
    ablate.add_argument("--output", type=Path, required=True)

    heldout = subparsers.add_parser(
        "held-out",
        help="measure final experiment states on the sealed test split",
    )
    heldout.add_argument("--experiment", type=Path, required=True)
    heldout.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "validate-data":
            result = validate_all_data()
            print(
                json.dumps(
                    {"counts": result.counts, "sha256": result.hashes},
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "ablate":
            run_ablation(output=args.output, provider_name=args.provider)
            print("ablation bundle created or verified")
            return 0
        if args.command == "held-out":
            run_heldout(experiment=args.experiment, output=args.output)
            print("held-out bundle created or verified after evolution completion")
            return 0
    except (ArtifactError, DatasetError, ExperimentError) as exc:
        print(f"evoharness: {exc}", file=sys.stderr)
        return 2
    except OSError:
        print("evoharness: io.error", file=sys.stderr)
        return 2

    print("evoharness: command.unavailable", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
