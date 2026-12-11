"""Interactive dashboard for the Fenwick and Segment Trees project.

Run from the repository root: python -m streamlit run app.py
The dashboard never modifies the official benchmark results.
"""

from pathlib import Path
from statistics import median

import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from experiments.dataset_generator import generate_dataset
from experiments.workload_generator import Query, generate_workload
from experiments.workload_benchmark import (
    COLORS, LABELS, STRUCTURES, measure, prepare_reference,
)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
NAMES = list(STRUCTURES)
FULL_NAMES = [LABELS[name] for name in NAMES]
MIB = 1024 ** 2


def run_live(names, size, queries, updates, range_pct, repetitions, seed, progress=None):
    """Use exactly the existing mixed-workload benchmark and correctness checks."""
    if not names or any(name not in STRUCTURES for name in names):
        raise ValueError("Select at least one valid structure.")
    if size < 1 or queries < 0 or updates < 0 or queries + updates == 0:
        raise ValueError("Invalid dataset size or operation counts.")
    if not 1 <= range_pct <= 100 or repetitions < 1:
        raise ValueError("Invalid range or repetition count.")
    values = generate_dataset(size=size, seed=seed)
    cap = max(1, size * range_pct // 100)
    workload = generate_workload(values, num_queries=queries, num_updates=updates,
                                 max_range_length=cap, seed=seed + 1, mixed=True)
    expected, total, final_values, assignments, deltas = prepare_reference(values, workload)
    lengths = [op.r - op.l + 1 for op in workload if isinstance(op, Query)]
    rows = []
    for rep in range(repetitions):
        offset = rep % len(names)
        for name in names[offset:] + names[:offset]:
            build, elapsed, checksum, final_sum = measure(
                name, values, deltas if name == "Fenwick" else assignments,
                expected, total, final_values,
            )
            rows.append({"structure": name, "repetition": rep + 1,
                         "build_ns": build, "workload_ns": elapsed,
                         "query_checksum": checksum, "final_sum": final_sum,
                         "dataset_size": size, "num_queries": queries,
                         "num_updates": updates, "max_range_length": cap,
                         "dataset_seed": seed, "workload_seed": seed + 1,
                         "mixed": True})
            if progress:
                progress(len(rows) / (len(names) * repetitions))
    frame = pd.DataFrame(rows)
    return frame, {"size": size, "queries": queries, "updates": updates,
                   "range_cap": cap, "mean_length": sum(lengths) / len(lengths) if lengths else None,
                   "repetitions": repetitions, "seed": seed}


def live_summary(frame):
    """Aggregate per-run durations, not separately rounded displayed values."""
    rows = []
    for name in NAMES:
        samples = frame[frame["structure"] == name]
        if samples.empty:
            continue
        rows.append({"structure": name,
                     "Build (ms)": median(samples["build_ns"]) / 1e6,
                     "Workload (ms)": median(samples["workload_ns"]) / 1e6,
                     "Build + workload (ms)": median(samples["build_ns"] + samples["workload_ns"]) / 1e6})
    return pd.DataFrame(rows)


def bar_chart(frame, column, unit, log=False):
    """Use the same colors as the original benchmark visualizations."""
    fig = Figure(figsize=(8.5, 3.4), facecolor="white", layout="constrained")
    ax = fig.subplots()
    names = frame["structure"].tolist()
    values = frame[column].tolist()
    bars = ax.barh([LABELS[name] for name in names], values,
                   color=[COLORS[name] for name in names], height=.58)
    ax.invert_yaxis()
    if log and min(values) > 0:
        ax.set_xscale("log")
        ax.set_xlim(min(values) / 2, max(values) * 3)
    else:
        ax.set_xlim(0, max(values) * 1.35 if max(values) > 0 else 1)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.9f}".rstrip("0").rstrip(".")))
    ax.bar_label(bars, labels=[f"{v:,.3f}" for v in values], padding=5, fontsize=9)
    ax.set_xlabel(unit + (" — logarithmic scale" if log and min(values) > 0 else ""))
    ax.grid(axis="x", color="#A8B5C5", linestyle="--", alpha=.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="y", length=0)
    st.pyplot(fig)


def display_table(frame):
    table = frame.copy()
    table["structure"] = table["structure"].map(LABELS)
    st.dataframe(table.rename(columns={"structure": "Data structure"}).round(4), hide_index=True)


def load_csv(path):
    if not path.is_file():
        st.warning(f"Missing result file: {path.relative_to(ROOT)}")
        return None
    try:
        return pd.read_csv(path)
    except (OSError, ValueError) as exc:
        st.error(f"Cannot load results: {exc}")
        return None


def overview():
    st.header("Overview")
    st.markdown("Compare four Python implementations for dynamic range queries and point updates. "
                "All public positions are **1-based** and query intervals are inclusive.")
    a, b, c = st.columns(3)
    a.metric("Implementations", 4)
    b.metric("Supported operations", "Sum / Min")
    c.metric("Core storage complexity", "O(n)")
    st.subheader("Time and storage complexity")
    st.table(pd.DataFrame([
        ["Naive Array", "O(n)", "O(k)", "O(1)", "n", "Sum, Min"],
        ["Fenwick (linear build)", "O(n)", "O(log n)", "O(log n)", "n + 1", "Sum"],
        ["Recursive Segment Tree", "O(n)", "O(log n)", "O(log n)", "4n", "Sum, Min"],
        ["Iterative Segment Tree", "O(n)", "O(log n)", "O(log n)", "2n", "Sum, Min"],
    ], columns=["Structure", "Build", "Query", "Update", "Array slots", "Operations"]))
    st.caption("Worst-case time bounds; k is the query length. Array slots are not total memory in bytes.")
    st.subheader("Assignment example")
    from src.fenwick_tree import FenwickTree
    from src.segment_tree import SegmentTree
    from src.iterative_segment_tree import IterativeSegmentTree
    values = [1, 3, 5, 7, 9]
    fenwick = FenwickTree.from_values(values)
    st.code("A = [1, 3, 5, 7, 9]", language="python")
    left, right = st.columns(2)
    l = left.number_input("Left index", min_value=1, max_value=5, value=2, step=1)
    r = right.number_input("Right index", min_value=int(l), max_value=5, value=max(4, int(l)), step=1)
    a, b, c = st.columns(3)
    a.metric("Fenwick sum", fenwick.range_sum(l, r))
    b.metric("Segment sum", SegmentTree(values).query(l, r))
    c.metric("Segment minimum", IterativeSegmentTree(values, "min").query(l, r))
    st.caption("The live benchmark compares sums only, so all four structures perform the same operation.")


def live_page():
    st.header("Live Benchmark")
    st.caption("Same dataset and mixed operation sequence for every selected structure. "
               "All query answers and updated positions are verified outside the timed sections.")
    with st.form("live_parameters"):
        selected = st.multiselect("Data structures", NAMES, default=NAMES, format_func=LABELS.get)
        a, b = st.columns(2)
        size = a.selectbox("Dataset size (n)", [100, 1000, 10000, 100000], index=2)
        queries = b.number_input("Range sum queries", 0, 10000, 1000, 100)
        updates = a.number_input("Point updates", 0, 10000, 1000, 100)
        repetitions = b.selectbox("Repetitions", [1, 3, 5], index=1)
        range_pct = a.selectbox("Maximum range length (% of n)", [1, 10, 100], index=2)
        seed = b.number_input("Dataset seed", 0, 1000000, 42, 1)
        submitted = st.form_submit_button("Run benchmark", type="primary")
    if submitted:
        # Do not silently display an old result after an unsuccessful new run.
        st.session_state.pop("live_result", None)
        if not selected or queries + updates == 0:
            st.error("Select a structure and at least one operation.")
        else:
            st.info("Live execution can take longer with large naive range queries.")
            progress = st.progress(0.0)
            try:
                with st.spinner("Running and verifying the benchmark..."):
                    st.session_state["live_result"] = run_live(
                        selected, int(size), int(queries), int(updates), int(range_pct),
                        int(repetitions), int(seed), progress.progress)
            except Exception as exc:
                st.error(f"Benchmark failed: {exc}")
            finally:
                progress.empty()
    if "live_result" not in st.session_state:
        return
    frame, meta = st.session_state["live_result"]
    st.success("Correctness verification passed for every completed run.")
    mean = f"{meta['mean_length']:,.1f}" if meta['mean_length'] is not None else "N/A"
    st.caption(f"Last run: n={meta['size']:,} | Q={meta['queries']:,} | U={meta['updates']:,} | "
               f"Range cap={meta['range_cap']:,} | Mean query length={mean} | "
               f"Repetitions={meta['repetitions']} | Seed={meta['seed']}")
    summary = live_summary(frame)
    fastest = summary.loc[summary["Workload (ms)"].idxmin()]
    a, b, c = st.columns(3)
    a.metric("Fastest workload", LABELS[fastest["structure"]])
    b.metric("Median workload", f"{fastest['Workload (ms)']:.3f} ms")
    naive = summary[summary["structure"] == "Naive"]
    c.metric("Speedup vs Naive", f"{naive.iloc[0]['Workload (ms)'] / fastest['Workload (ms)']:.2f}×" if not naive.empty else "N/A")
    metric = st.radio("Timing metric", ["Workload (ms)", "Build (ms)", "Build + workload (ms)"], horizontal=True)
    log = st.checkbox("Logarithmic time axis", value=True, key="live_log")
    bar_chart(summary, metric, "Time (ms)", log)
    display_table(summary)
    st.caption("Medians from this run only. Build + workload is the median of per-run totals. "
               "Reference generation and validation are excluded; the mixed-loop time includes dispatch and answer collection.")
    with st.expander("Raw measurements"):
        st.dataframe(frame, hide_index=True)
    st.download_button("Download live CSV", frame.to_csv(index=False).encode("utf-8"),
                       file_name="live_benchmark.csv", mime="text/csv")


def gallery():
    st.header("Experimental Results")
    st.caption("Original figures committed to the repository. No new experiments are executed here.")
    choices = {
        "Baseline benchmark": [RESULTS / "plots" / "baseline_100000"],
        "Fenwick build optimization": [RESULTS / "fenwick_build"],
        "Recursive vs Iterative": [RESULTS / "plots" / "segment_tree_comparison", RESULTS / "segment_tree_comparison"],
        "Scalability analysis": [RESULTS / "plots" / "scalability", RESULTS / "scalability"],
        "Memory profiling": [RESULTS / "memory_profiling"],
        "Workload & range length": [RESULTS / "workload_analysis"],
    }
    choice = st.selectbox("Experiment", list(choices))
    paths = sorted({p for folder in choices[choice] if folder.is_dir() for p in folder.rglob("*.png")})
    if not paths:
        st.warning("No PNG figures found for this experiment in the local repository.")
        return
    for p in paths:
        st.subheader(p.stem.replace("_", " ").title())
        st.image(str(p))
        st.caption(str(p.relative_to(ROOT)))


def performance():
    st.header("Performance Comparison")
    st.caption("Interactive filters on the stored CSV measurements, using medians across repetitions.")
    experiment = st.radio("Compare", ["Mixed workload times", "Retained memory"], horizontal=True)
    if experiment == "Mixed workload times":
        frame = load_csv(RESULTS / "workload_analysis" / "workload_profile.csv")
        if frame is None:
            return
        a, b = st.columns(2)
        workload = a.selectbox("Workload", frame["workload"].unique().tolist())
        range_type = b.selectbox("Range length", frame["range_type"].unique().tolist())
        filtered = frame[(frame["workload"] == workload) & (frame["range_type"] == range_type)]
        summary = live_summary(filtered)
        if summary.empty:
            st.warning("No measurements for this combination.")
            return
        metric = st.radio("Metric", ["Workload (ms)", "Build (ms)", "Build + workload (ms)"], key="archive_metric", horizontal=True)
        baseline = summary.loc[summary["structure"] == "Naive", metric]
        if not baseline.empty:
            summary["Speedup vs Naive (×)"] = baseline.iloc[0] / summary[metric]
        st.caption(f"Stored dataset: n={int(filtered.iloc[0]['dataset_size']):,}; "
                   f"Q={int(filtered.iloc[0]['num_queries']):,}, U={int(filtered.iloc[0]['num_updates']):,}.")
        bar_chart(summary, metric, "Time (ms)", st.checkbox("Logarithmic time axis", True, key="archive_log"))
        display_table(summary)
    else:
        frame = load_csv(RESULTS / "memory_profiling" / "memory_profile.csv")
        if frame is None:
            return
        size = st.selectbox("Dataset size (n)", sorted(frame["dataset_size"].unique().tolist()), format_func=lambda n: f"{n:,}")
        filtered = frame[frame["dataset_size"] == size]
        rows = []
        for name in NAMES:
            samples = filtered[filtered["structure"] == name]
            if not samples.empty:
                rows.append({"structure": name, "Retained (MiB)": median(samples["retained_bytes"]) / MIB,
                             "Peak (MiB)": median(samples["peak_bytes"]) / MIB,
                             "Array slots": int(median(samples["allocated_slots"]))})
        summary = pd.DataFrame(rows)
        if summary.empty:
            st.warning("No memory measurements for this size.")
            return
        metric = st.radio("Metric", ["Retained (MiB)", "Peak (MiB)", "Array slots"], horizontal=True)
        bar_chart(summary, metric, "Slots" if metric == "Array slots" else "Memory (MiB)")
        display_table(summary)
        recursive = summary.loc[summary["structure"] == "Recursive", "Retained (MiB)"]
        iterative = summary.loc[summary["structure"] == "Iterative", "Retained (MiB)"]
        if not recursive.empty and not iterative.empty:
            st.metric("Iterative retained-memory reduction vs Recursive", f"{100 * (1 - iterative.iloc[0] / recursive.iloc[0]):.2f}%")
        st.caption("tracemalloc: incremental Python allocations during construction; input objects already allocated are excluded. Not total process RAM.")
    with st.expander("Source measurements"):
        st.dataframe(filtered, hide_index=True)


def conclusions():
    st.header("Conclusions")
    st.markdown("""
    **Naive Array** — A useful baseline with constant-time point assignments and low
    construction overhead. It can win when queries are infrequent and short.

    **Fenwick Tree** — A compact choice for dynamic range sums with logarithmic
    queries and updates; the linear-time build reduces preprocessing cost.

    **Recursive Segment Tree** — Supports sum and minimum, with a natural interval-based
    formulation that can serve as a basis for more advanced extensions.

    **Iterative Segment Tree** — Supports the same operations with compact 2n array
    storage instead of the recursive implementation's 4n slots.
    """)
    st.info("There is no universally fastest structure. Consider query type, range length, "
            "update frequency, construction cost and memory requirements.")
    st.caption("Recorded timings are specific to the measured environment and workloads. "
               "Live timings are demonstrations, not replacements for the official experiments.")


def main():
    st.set_page_config(page_title="Fenwick & Segment Trees", page_icon="📊", layout="wide")
    st.sidebar.title("Range Query Lab")
    st.sidebar.caption("Advanced Algorithms & Data Structures")
    pages = {"Overview": overview, "Live Benchmark": live_page, "Experimental Results": gallery,
             "Performance Comparison": performance, "Conclusions": conclusions}
    page = st.sidebar.radio("Navigation", list(pages))
    st.sidebar.divider()
    st.sidebar.markdown("[Project repository](https://github.com/ChristosNotis/fenwick-segment-trees)")
    st.sidebar.caption("Official results are read-only. Live CSV export is optional.")
    st.title("Fenwick & Segment Trees")
    pages[page]()


if __name__ == "__main__":
    main()
