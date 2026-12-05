"""Generate small committed synthetic sample files in data/sample/."""

from __future__ import annotations

from pathlib import Path

from valuation.synthetic import generate_synthetic_dataset, save_synthetic_dataset


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    sample_dir = root / "data" / "sample"
    ds = generate_synthetic_dataset(
        seed=2026,
        n_bonds=60,
        n_business_days=504,
        stress_days=60,
        n_requests=40,
    )
    paths = save_synthetic_dataset(ds, sample_dir, include_truth=False)
    for name, path in paths.items():
        print(f"Generated synthetic {name}: {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
