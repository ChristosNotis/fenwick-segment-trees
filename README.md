# Fenwick Trees and Segment Trees

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Python CI](https://github.com/ChristosNotis/fenwick-segment-trees/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/ChristosNotis/fenwick-segment-trees/actions/workflows/tests.yml)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](#interactive-dashboard)

Python implementations and experimental evaluation of Fenwick Trees (Binary Indexed Trees) and Segment Trees, developed for the **Advanced Algorithms and Data Structures** course (Assignment 17).

The project includes a naive array baseline, optimized tree implementations, reproducible benchmarks, automated correctness tests, and an interactive dashboard for exploring range-query performance.

## Contents

- [Implementations](#implementations)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Usage example](#usage-example)
- [Testing and continuous integration](#testing-and-continuous-integration)
- [Running the experiments](#running-the-experiments)
- [Archived results](#archived-results)
- [Interactive dashboard](#interactive-dashboard)
- [Measurement notes](#measurement-notes)
- [Technical report](#technical-report)

## Implementations

| Data structure | Construction | Range query | Point update | Storage slots | Supported queries |
| --- | --- | --- | --- | --- | --- |
| Naive Array | O(n) | O(k) | O(1) | n | Sum, min |
| Fenwick Tree | O(n) optimized / O(n log n) original | O(log n) | O(log n) | n + 1 | Sum |
| Recursive Segment Tree | O(n) | O(log n) | O(log n) | 4n | Sum, min |
| Iterative Segment Tree | O(n) | O(log n) | O(log n) | 2n | Sum, min |

Here, `n` is the input size and `k = r - l + 1` is the number of elements in a query. Query and update bounds are worst-case time complexities. All four implementations use O(n) storage. Storage slots are internal list lengths, not total memory in bytes.

All public positions are **1-based** and query intervals `[l, r]` are inclusive. Fenwick updates add a delta; the other implementations replace an element with a new value.

## Repository structure

```text
fenwick-segment-trees/
├── .github/workflows/tests.yml   # Automated CI checks
├── src/
│   ├── fenwick_tree.py           # Fenwick Tree and linear construction
│   ├── segment_tree.py           # Recursive Segment Tree
│   ├── iterative_segment_tree.py # Bottom-up Segment Tree
│   └── naive.py                  # Direct traversal baseline
├── experiments/
│   ├── dataset_generator.py
│   ├── workload_generator.py
│   ├── benchmark.py
│   ├── result_exporter.py
│   ├── visualization.py
│   ├── benchmark_fenwick_build.py
│   ├── segment_tree_benchmark.py
│   ├── segment_tree_visualization.py
│   ├── scalability_benchmark.py
│   ├── scalability_visualization.py
│   ├── memory_benchmark.py
│   └── workload_benchmark.py
├── tests/                        # Automated test suite
├── results/                      # Raw measurements and generated plots
├── report/                       # Academic technical report
│   └── technical_report.pdf      # Final report (Greek)
├── app.py                        # Streamlit dashboard
├── requirements.txt              # Core experiment and test dependencies
├── requirements-dashboard.txt    # Core + dashboard dependencies
└── README.md
```

## Installation

Use **Python 3.14** (the project has been tested with CPython 3.14.10) and Git. Run all commands from the repository root.

```bash
git clone https://github.com/ChristosNotis/fenwick-segment-trees.git
cd fenwick-segment-trees
python -m venv .venv
```

Activate the virtual environment:

**Windows (PowerShell)**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

On systems where `python` is unavailable before activation, use the Python 3.14 executable (for example, `python3.14`) to create the environment.

Install and check the dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip check
```

For the optional dashboard, install `requirements-dashboard.txt` instead; it already includes `requirements.txt`.

## Usage example

The assignment example uses the array `[1, 3, 5, 7, 9]`.

```python
from src.fenwick_tree import FenwickTree
from src.segment_tree import SegmentTree
from src.iterative_segment_tree import IterativeSegmentTree
from src.naive import NaiveArray

values = [1, 3, 5, 7, 9]
fenwick = FenwickTree.from_values(values)
recursive = SegmentTree(values, "sum")
iterative = IterativeSegmentTree(values, "sum")
naive = NaiveArray(values, "sum")
minimum = SegmentTree(values, "min")

assert fenwick.prefix_sum(3) == 9
assert fenwick.range_sum(2, 4) == 15
assert recursive.query(2, 4) == iterative.query(2, 4) == naive.query(2, 4) == 15
assert minimum.query(1, 5) == 1

# Replace the third element (5) with 10.
fenwick.update(3, 5)  # Add delta = 10 - 5.
for tree in (recursive, iterative, naive):
    tree.update(3, 10)
minimum.update(3, 10)

assert fenwick.range_sum(1, 5) == 30
assert all(tree.query(1, 5) == 30 for tree in (recursive, iterative, naive))
assert minimum.query(3, 4) == 7
```

## Testing and continuous integration

Run the complete test suite:

```bash
python -m pytest tests/ -v
```

The suite covers range queries, point updates, linear Fenwick construction, recursive and iterative Segment Trees, randomized consistency, boundary cases, invalid inputs, dataset and workload generation, benchmark logic, CSV export, and visualization.

The verified CI run for the dashboard introduction passed **159 tests and 35 subtests**, plus all nine mixed-workload smoke-test scenarios. See the [CI run](https://github.com/ChristosNotis/fenwick-segment-trees/actions/runs/48761338707).

The [GitHub Actions workflow](.github/workflows/tests.yml) runs on pushes to `main`, pull requests targeting `main`, and manual dispatch. It installs the core requirements on Ubuntu with Python 3.14, runs pytest, and executes a small mixed-workload benchmark. The Streamlit UI is not part of this automated suite.

For a lightweight local benchmark check:

```bash
python -m experiments.workload_benchmark --size 1000 --operations 100 --repetitions 1 --output-dir results/local_workload_smoke --no-plots
```

Choose a new output directory if the previous one exists. Temporary directories matching `results/*_smoke*/` are ignored by Git.

## Running the experiments

The following commands reproduce the benchmark configurations while writing to new paths under `results/reproduced/`. Do not reuse an existing output path; several exporters deliberately reject overwrites. Full-size experiments, especially naive queries on large arrays, may take substantial time.

### 1. Baseline comparison

100,000 elements, 10,000 range-sum queries and 10,000 point updates. Compares the Naive Array, original Fenwick construction, and Recursive Segment Tree. Queries are executed before updates.

```bash
python -m experiments.benchmark --size 100000 --queries 10000 --updates 10000 --seed 42 --output results/reproduced/baseline_100000.csv
python -m experiments.visualization results/reproduced/baseline_100000.csv --output-dir results/reproduced/baseline_plots
```

### 2. Fenwick construction optimization

Compares repeated point-update construction with the O(n) build, across four input sizes and six repetitions.

```bash
python -m experiments.benchmark_fenwick_build --sizes 1000 10000 100000 1000000 --repetitions 6 --seed 42 --output-dir results/reproduced/fenwick_build
```

This produces `measurements.csv` and two PNG plots.

### 3. Recursive vs. Iterative Segment Tree

100,000 elements, 10,000 queries, 10,000 updates, five repetitions.

```bash
python -m experiments.segment_tree_benchmark --size 100000 --queries 10000 --updates 10000 --repetitions 5 --seed 42 --output-dir results/reproduced/segment_tree
python -m experiments.segment_tree_visualization results/reproduced/segment_tree --output-dir results/reproduced/segment_tree_plots
```

### 4. Scalability analysis

Compares all four implementations across 1,000 to 1,000,000 elements, with 1,000 queries and 1,000 updates per repetition. Uses the optimized Fenwick construction.

```bash
python -m experiments.scalability_benchmark --sizes 1000 10000 100000 1000000 --queries 1000 --updates 1000 --repetitions 3 --seed 42 --output-dir results/reproduced/scalability
python -m experiments.scalability_visualization results/reproduced/scalability --output-dir results/reproduced/scalability_plots
```

### 5. Memory profiling

Records incremental retained and peak Python allocations during construction, together with the internal storage capacity. Three repetitions per input size.

```bash
python -m experiments.memory_benchmark --sizes 1000 10000 100000 1000000 --repetitions 3 --seed 42 --output-dir results/reproduced/memory
```

This produces `memory_profile.csv` and two PNG plots.

### 6. Mixed workload and range length analysis

Nine scenarios combine query/update ratios of 90/10, 50/50 and 10/90 with maximum query lengths of 1%, 10% and 100% of the dataset. Uses 100,000 elements, 2,000 interleaved operations per scenario and three repetitions.

```bash
python -m experiments.workload_benchmark --size 100000 --operations 2000 --repetitions 3 --seed 42 --output-dir results/reproduced/workload
```

This produces `workload_profile.csv` and two PNG plots. The workload time excludes construction, which is recorded separately.

Use `python -m experiments.<module> --help` to inspect the available command-line arguments for a specific experiment (replace `<module>` with its actual name).

## Archived results

The original measurements and figures are included in the repository. No benchmark needs to be rerun to inspect them.

| Experiment | Raw data | Figures |
| --- | --- | --- |
| Baseline comparison | [CSV](results/baseline_100000.csv) | [Plots](results/plots/baseline_100000/) |
| Fenwick construction | [CSV](results/fenwick_build/baseline/measurements.csv) | [Plots](results/fenwick_build/baseline/plots/) |
| Segment Tree comparison | [CSV runs](results/segment_tree_comparison/) | [Plots](results/plots/segment_tree_comparison/) |
| Scalability | [CSV runs](results/scalability/) | [Plots](results/plots/scalability/) |
| Memory profiling | [CSV](results/memory_profiling/memory_profile.csv) | [Plots](results/memory_profiling/plots/) |
| Mixed workload analysis | [CSV](results/workload_analysis/workload_profile.csv) | [Plots](results/workload_analysis/plots/) |

### Example output

![Range sum query scalability](results/plots/scalability/query_scalability.png)

## Interactive dashboard

Install the additional dependencies in the virtual environment:

```bash
python -m pip install -r requirements-dashboard.txt
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in a browser. Stop the application with `Ctrl+C` in the terminal.

The dashboard includes:

- **Overview:** supported operations, complexity and an interactive assignment example.
- **Live Benchmark:** select structures, dataset size, queries, updates, range cap, seed and repetitions. Run verified experiments, compare timings and export raw CSV data.
- **Experimental Results:** browse the archived plots.
- **Performance Comparison:** explore archived mixed-workload timings, memory measurements and storage capacities.
- **Conclusions:** interpret the trade-offs between structures.

Live runs use the same mixed-workload benchmark functions as the command-line experiments and do not overwrite archived results. An exported live CSV is a separate measurement.

## Measurement notes

- Default dataset and workload seeds are 42 and 43, respectively; the Fenwick construction experiment uses dataset seed 42. Inputs are generated reproducibly, with uniform integer values by default.
- Compared structures receive equivalent datasets and logical operation sequences. Fenwick update deltas are prepared before timing. The mixed workload uses a separate reference list to verify query answers and the final state.
- Timing uses `time.perf_counter_ns()`; raw durations are stored in nanoseconds and displayed in milliseconds. Repeated experiments report medians, with execution order rotated or alternated to reduce order bias.
- The baseline and scalability experiments measure construction, queries and updates separately. Mixed-workload timing measures the interleaved operations as a whole; data preparation and correctness verification are outside the timed interval.
- Memory profiling uses `tracemalloc` after the input dataset has been allocated. It measures additional traced Python allocations during construction, not process RSS or total application memory. Slot counts are reported independently of bytes.
- The archived measurements were collected on Windows using CPython 3.14.10; hardware and environment metadata are stored in the CSV files. Timing and allocation values vary across systems. CI verifies correctness rather than enforcing performance thresholds.

## Technical report

The final academic report for Assignment 17 is available here:

**[Technical Report (PDF)](report/technical_report.pdf)** — *Δέντρα Fenwick και Δέντρα Τμημάτων*.

The report is written in Greek and documents the theory, methodology, experimental results, and conclusions. It is authored by Ντένις Λέσι and Χρήστος Νότης.

This README documents the software and the steps for reproducing its experiments.
