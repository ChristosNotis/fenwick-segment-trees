"""
CSV export for data structure benchmark results.

Stores raw execution times, experiment configuration,
correctness information, and execution environment metadata.
"""

from __future__ import annotations

import csv
import platform

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

# Import only for static type checking to avoid a circular import.
if TYPE_CHECKING:
    from experiments.benchmark import BenchmarkResult


@dataclass(frozen=True, slots=True)
class BenchmarkMetadata:
    """
    Store the configuration required to reproduce an experiment.

    Dataset and workload seeds are recorded separately because
    they control independent random generators.
    """

    dataset_size: int
    dataset_seed: int
    workload_seed: int
    max_range_length: int
    distribution: str = "uniform"
    min_value: int = -1000
    max_value: int = 1000
    min_range_length: int = 1
    mixed: bool = False


def export_results(
    results: list[BenchmarkResult],
    metadata: BenchmarkMetadata,
    output_path: Path | None = None
) -> Path:
    """
    Export benchmark results and metadata to a CSV file.

    Each row represents one data structure in the experiment.

    If no output path is supplied, generate a timestamped
    filename inside the results directory.

    Existing files are never overwritten.

    Parameters:
        results: Completed benchmark measurements.
        metadata: Configuration used for the experiment.
        output_path: Optional destination file.

    Returns:
        Path to the generated CSV file.

    Raises:
        ValueError: If no benchmark results are provided.
        FileExistsError: If the destination already exists.

    Time complexity: O(m).
    Auxiliary space complexity: O(m).

    Here, m is the number of benchmark result records.
    """
    if not results:
        raise ValueError("No benchmark results to export")

    # Use UTC to make timestamps comparable across time zones.
    now = datetime.now(timezone.utc)

    if output_path is None:
        timestamp = now.strftime("%Y%m%d_%H%M%S_%f")

        output_path = Path("results") / f"benchmark_{timestamp}.csv"

    # Create missing directories before opening the file.
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Collect environment information once per experiment.
    environment = {
        "timestamp_utc": now.isoformat(),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "architecture": platform.machine()
    }

    configuration = asdict(metadata)

    # Combine configuration, measurements, and environment
    # information into a flat record for each data structure.
    rows = [
        {
            **configuration,
            **asdict(result),
            **environment
        }
        for result in results
    ]

    # Use exclusive creation mode to protect previous results.
    # newline="" prevents extra blank lines on Windows.
    with output_path.open(
        "x",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    return output_path
