"""
Tests for benchmark visualization.

Verify CSV loading, unit conversion, chart generation,
and rejection of inconsistent experimental data.
"""

import csv

from pathlib import Path

import pytest

from experiments.benchmark import BenchmarkResult
from experiments.result_exporter import (
    BenchmarkMetadata,
    export_results
)
from experiments.visualization import (
    load_results,
    create_plots
)


@pytest.fixture
def sample_csv(tmp_path: Path) -> Path:
    """
    Generate a temporary benchmark CSV using deterministic
    measurements rather than hardware-dependent timings.
    """
    results = [
        BenchmarkResult(
            structure="Naive",
            build_ns=1_000_000,
            query_ns=100_000_000,
            update_ns=2_000_000,
            num_queries=100,
            num_updates=100,
            query_checksum=250,
            final_sum=50
        ),
        BenchmarkResult(
            structure="Fenwick",
            build_ns=5_000_000,
            query_ns=10_000_000,
            update_ns=3_000_000,
            num_queries=100,
            num_updates=100,
            query_checksum=250,
            final_sum=50
        ),
        BenchmarkResult(
            structure="Segment",
            build_ns=4_000_000,
            query_ns=20_000_000,
            update_ns=6_000_000,
            num_queries=100,
            num_updates=100,
            query_checksum=250,
            final_sum=50
        )
    ]

    metadata = BenchmarkMetadata(
        dataset_size=1000,
        dataset_seed=42,
        workload_seed=43,
        max_range_length=1000
    )

    return export_results(
        results,
        metadata,
        tmp_path / "benchmark.csv"
    )


def test_load_results(sample_csv: Path) -> None:
    """Verify CSV parsing and conversion to milliseconds."""
    results, subtitle = load_results(sample_csv)

    assert len(results) == 3

    assert results[0].structure == "Naive"
    assert results[0].build_ms == 1.0
    assert results[0].query_ms == 100.0
    assert results[0].update_ms == 2.0

    assert results[1].query_ms == 10.0

    assert "n = 1,000" in subtitle


def test_create_plots(
    sample_csv: Path,
    tmp_path: Path
) -> None:
    """Verify that all four valid PNG files are generated."""
    output_dir = tmp_path / "plots"

    files = create_plots(
        sample_csv,
        output_dir
    )

    assert len(files) == 4

    assert {path.name for path in files} == {
        "build_time.png",
        "query_time.png",
        "update_time.png",
        "query_speedup.png"
    }

    for path in files:
        assert path.exists()
        assert path.stat().st_size > 0

        # A valid PNG file begins with this byte signature.
        with path.open("rb") as file:
            assert file.read(8) == b"\x89PNG\r\n\x1a\n"


@pytest.mark.parametrize(
    "invalid_case",
    [
        "missing_naive",
        "duplicate_structure",
        "different_experiment",
        "zero_query_time"
    ]
)
def test_invalid_csv(
    sample_csv: Path,
    invalid_case: str
) -> None:
    """Reject CSV files unsuitable for valid comparisons."""
    with sample_csv.open(
        newline="",
        encoding="utf-8"
    ) as file:
        rows = list(csv.DictReader(file))

    fields = list(rows[0])

    # Introduce one controlled error into an otherwise
    # valid benchmark file.
    if invalid_case == "missing_naive":
        rows = [
            row for row in rows
            if row["structure"] != "Naive"
        ]

    elif invalid_case == "duplicate_structure":
        rows[1]["structure"] = "Naive"

    elif invalid_case == "different_experiment":
        rows[1]["dataset_size"] = "5000"

    elif invalid_case == "zero_query_time":
        rows[1]["query_ns"] = "0"

    with sample_csv.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(ValueError):
        load_results(sample_csv)
