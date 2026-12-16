"""Entry points for the small example and the historical study."""

import argparse
from pathlib import Path

from .demo import demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    example = commands.add_parser("demo", help="Try a synthetic example without dependencies")
    example.add_argument("--line", type=float, default=49.5, help="A half-yard line")
    example.add_argument("--prediction", type=float, default=51.0)
    score = commands.add_parser("score", help="Replay the probability scores from weekly totals")
    score.add_argument(
        "--weight",
        type=float,
        default=0.5,
        help="0 for a flat 50%%, 1 for the original forecast (default 0.5)",
    )
    score.add_argument(
        "--details",
        action="store_true",
        help="Show interval coverage, ranking, and sensitivity to the week",
    )
    study = commands.add_parser("study", help="Run the analysis on the two local input tables")
    study.add_argument("--data", type=Path, required=True, help="Directory with the input CSVs")
    study.add_argument("--out", type=Path, required=True, help="New output directory")
    study.add_argument(
        "--with-tuned", action="store_true", help="Also run the separate 500-tree forest study"
    )
    args = parser.parse_args()
    try:
        if args.command == "demo":
            demo(args.line, args.prediction)
        elif args.command == "score":
            from .confidence import report

            report(args.weight, details=args.details)
        else:
            from .study import run

            run(args.data, args.out, with_tuned=args.with_tuned)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
