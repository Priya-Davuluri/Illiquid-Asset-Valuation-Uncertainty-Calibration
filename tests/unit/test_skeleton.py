"""Package and CLI parser smoke tests."""

from valuation import __version__
from valuation.cli import build_parser


def test_package_version() -> None:
    assert __version__ == "0.1.0"


def test_cli_subcommands_registered() -> None:
    parser = build_parser()
    for cmd in ("demo", "generate", "train", "evaluate"):
        args = parser.parse_args([cmd])
        assert args.command == cmd
    pred_args = parser.parse_args(["predict", "--input", "in.csv", "--output", "out.csv"])
    assert pred_args.command == "predict"
