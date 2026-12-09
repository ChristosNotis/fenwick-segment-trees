"""
Tests for benchmark result export.

Verify CSV contents, metadata preservation, automatic
directory creation, and protection of existing results.
"""

import csv
import sys

from pathlib import Path

import pytest

from experiments.benchmark import BenchmarkResult, main
from experiments.result_exporter import (
    BenchmarkMetadata,
    export_results
)


@pytest.fixture
def sample_result() -> BenchmarkResult:
    """Provide deterministic measurements without running a timer."""
    return BenchmarkResult(
        structure="Fenwick",
        build_ns=123456,
        query_ns=234567,
        update_ns=345678,
        num_queries=100,
        num_updates=100,
        query_checksum=250,
        final_sum=50
    )


@pytest.fixture
def sample_metadata() -> BenchmarkMetadata:
    """Provide a reproducible experiment configuration."""
    return BenchmarkMetadata(
        dataset_size=1000,
        dataset_seed=42,
        workload_seed=43,
        max_range_length=1000
    )


def test_export_contents(
    tmp_path: Path,
    sample_result: BenchmarkResult,
    sample_metadata: BenchmarkMetadata
) -> None:
    """Verify that exported measurements retain their raw precision."""
    output = tmp_path / "nested" / "benchmark.csv"

    path = export_results(
        [sample_result],
        sample_metadata,
        output
    )

    # The exporter must also create missing parent directories.
    assert path == output
    assert path.exists()

    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 1

    row = rows[0]

    assert row["structure"] == "Fenwick"
    assert row["build_ns"] == "123456"
    assert row["query_ns"] == "234567"
    assert row["update_ns"] == "345678"
    assert row["num_queries"] == "100"
    assert row["num_updates"] == "100"
    assert row["query_checksum"] == "250"
    assert row["final_sum"] == "50"

    # CSV readers return field values as strings by default.
    assert row["dataset_size"] == "1000"
    assert row["dataset_seed"] == "42"
    assert row["workload_seed"] == "43"
    assert row["distribution"] == "uniform"
    assert row["max_range_length"] == "1000"
    assert row["mixed"] == "False"

    assert row["timestamp_utc"]
    assert row["python_version"]
    assert row["platform"]


def test_prevent_overwrite(
    tmp_path: Path,
    sample_result: BenchmarkResult,
    sample_metadata: BenchmarkMetadata
) -> None:
    """Ensure existing experiment results are never overwritten."""
    output = tmp_path / "existing.csv"

    output.write_text("Original content", encoding="utf-8")

    with pytest.raises(FileExistsError):
        export_results(
            [sample_result],
            sample_metadata,
            output
        )

    assert output.read_text(
        encoding="utf-8"
    ) == "Original content"


def test_empty_results(
    tmp_path: Path,
    sample_metadata: BenchmarkMetadata
) -> None:
    """Reject an export containing no measurements."""
    output = tmp_path / "empty.csv"

    with pytest.raises(ValueError):
        export_results([], sample_metadata, output)

    assert not output.exists()


@pytest.mark.parametrize("custom_output", [True, False])
def test_benchmark_export_integration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    custom_output: bool
) -> None:
    """Verify automatic CSV export from the benchmark entry point."""

    # Isolate all generated files from the actual project directory.
    monkeypatch.chdir(tmp_path)

    arguments = [
        "benchmark",
        "--size", "10",
        "--queries", "5",
        "--updates", "5"
    ]

    if custom_output:
        arguments.extend(["--output", "custom.csv"])

    # Simulate command-line arguments without launching a subprocess.
    monkeypatch.setattr(sys, "argv", arguments)

    main()

    if custom_output:
        files = [tmp_path / "custom.csv"]
    else:
        files = list(
            (tmp_path / "results").glob("benchmark_*.csv")
        )

    assert len(files) == 1
    assert files[0].exists()

    with files[0].open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    # One row must be exported for each implementation.
    assert len(rows) == 3

    assert {row["structure"] for row in rows} == {
        "Naive", "Fenwick", "Segment"
    }

    for row in rows:
        assert row["dataset_size"] == "10"
        assert row["num_queries"] == "5"
        assert row["num_updates"] == "5"
