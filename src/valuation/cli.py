"""Command-line interface for the illiquid bond valuation engine."""

from __future__ import annotations

import argparse
import platform
import sys

from valuation import __version__


def _cmd_demo() -> int:
    """Run the Phase 1 placeholder check inside the runtime environment."""
    print(f"yubi-illiquid-valuation v{__version__} (Phase 1 skeleton)")
    print(f"Python: {platform.python_version()} ({platform.machine()})")
    print("Status: placeholder CLI active; bond math, ML, and conformal engine implemented in Phases 2-6.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="valuation",
        description="Illiquid Fixed-Income Asset Valuation & Uncertainty Calibration CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("demo", help="Run end-to-end demonstration pipeline")
    subparsers.add_parser("generate", help="Generate synthetic evaluation dataset (Phase 3)")
    subparsers.add_parser("train", help="Train spread and conformal uncertainty models (Phase 6)")

    predict_parser = subparsers.add_parser("predict", help="Price bonds from input CSV/JSON (Phase 6)")
    predict_parser.add_argument("--input", required=False, help="Input file path (CSV or JSON)")
    predict_parser.add_argument("--output", required=False, help="Output file path (CSV or JSON)")

    subparsers.add_parser("evaluate", help="Run evaluation and stress benchmarks (Phase 7)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "demo":
        return _cmd_demo()
    print(f"Command '{args.command}' is not implemented yet (scheduled for later phases).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
