"""Phase 1 smoke tests verifying package structure and CLI placeholder."""

from valuation import __version__
from valuation.cli import main


def test_package_version() -> None:
    assert __version__ == "0.1.0"


def test_cli_demo_placeholder(capsys) -> None:
    rc = main(["demo"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "yubi-illiquid-valuation" in captured.out
