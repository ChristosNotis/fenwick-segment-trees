"""
Tests for Fenwick construction benchmarking.

Verify repeated measurements, execution ordering,
statistical aggregation, CSV export, and chart generation.
"""

import csv

from pathlib import Path

import pytest

from experiments.benchmark_fenwick_build import (
    BuildMeasurement,
    run_build_benchmark,
    summarize_results,
    export_measurements,
    create_build_plots
)


@pytest.fixture
def sample_measurements() -> list[BuildMeasurement]:
    """
    Provide deterministic timing records for statistical
    tests without depending on hardware performance.
    """
    return [
        BuildMeasurement(
            size=1000,
            seed=42,
            repetition=1,
            first_method="original",
            original_ns=100_000,
            optimized_ns=20_000
        ),
        BuildMeasurement(
            size=1000,
            seed=42,
            repetition=2,
            first_method="optimized",
            original_ns=120_000,
            optimized_ns=30_000
        ),
        BuildMeasurement(
            size=1000,
            seed=42,
            repetition=3,
            first_method="original",
            original_ns=140_000,
            optimized_ns=40_000
        )
    ]


def test_repeated_benchmark() -> None:
    """Verify measurement counts and alternating order."""
    results = run_build_benchmark(
        sizes=[10, 100],
        repetitions=2
    )

    assert len(results) == 4

    for size in (10, 100):

        records = [
            result
            for result in results
            if result.size == size
        ]

        assert len(records) == 2

        assert records[0].first_method == "original"
        assert records[1].first_method == "optimized"

        for record in records:
            assert record.original_ns >= 0
            assert record.optimized_ns >= 0


@pytest.mark.parametrize(
    "sizes, repetitions",
    [
        ([], 2),
        ([0, 100], 2),
        ([100], 0)
    ]
)
def test_invalid_configuration(
    sizes: list[int],
    repetitions: int
) -> None:
    """Reject invalid dataset sizes and repetition counts."""
    with pytest.raises(ValueError):
        run_build_benchmark(
            sizes,
            repetitions
        )


def test_statistical_summary(
    sample_measurements: list[BuildMeasurement]
) -> None:
    """Verify median execution times and speedup calculations."""
    summaries = summarize_results(sample_measurements)

    assert len(summaries) == 1

    summary = summaries[0]

    assert summary.size == 1000
    assert summary.original_median_ns == 120_000
    assert summary.optimized_median_ns == 30_000

    # Speedup = 120,000 / 30,000.
    assert summary.speedup == 4.0


def test_csv_export(
    tmp_path: Path,
    sample_measurements: list[BuildMeasurement]
) -> None:
    """Verify raw measurements are preserved in CSV format."""
    path = export_measurements(
        sample_measurements,
        tmp_path / "measurements.csv"
    )

    assert path.exists()

    with path.open(
        newline="",
        encoding="utf-8"
    ) as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 3

    assert rows[0]["size"] == "1000"
    assert rows[0]["original_ns"] == "100000"
    assert rows[0]["optimized_ns"] == "20000"
    assert rows[0]["seed"] == "42"

    # Previous measurements must not be overwritten.
    with pytest.raises(FileExistsError):
        export_measurements(
            sample_measurements,
            path
        )


def test_plot_generation(
    tmp_path: Path,
    sample_measurements: list[BuildMeasurement]
) -> None:
    """Verify that both performance charts are valid PNG files."""
    summaries = summarize_results(sample_measurements)

    files = create_build_plots(
        summaries,
        tmp_path / "plots"
    )

    assert len(files) == 2

    assert {path.name for path in files} == {
        "fenwick_build_scalability.png",
        "fenwick_build_speedup.png"
    }

    for path in files:
        assert path.exists()
        assert path.stat().st_size > 0

        # Verify the PNG file signature.
        with path.open("rb") as file:
            assert file.read(8) == b"\x89PNG\r\n\x1a\n"
