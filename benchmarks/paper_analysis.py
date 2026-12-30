#!/usr/bin/env python3
r"""Headless paper analysis for EdgeSyncDAQ ablation results.

One command reads every trial row from ``benchmarks/results`` and writes:

* Descriptive tables: median, IQR, and bootstrap 95% CI per variant.
* Comparison tables: Cliff's delta effect size and Mann-Whitney U tests with
  Holm-Bonferroni correction against a control variant per profile.
* Camera-ready figures (median with 95% CI) for the main metrics.

No SciPy dependency is needed. Statistics use pure Python.

Example:
    python benchmarks/paper_analysis.py
    python benchmarks/paper_analysis.py --input benchmarks/results/ablation_results_reviewed.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = HERE / "results"
DEFAULT_OUTPUT_DIR = HERE / "paper"

CURATED_METRICS = [
    "effective_output_mib_s",
    "sustained_write_mib_s",
    "drop_rate_percent",
    "mean_enqueue_fps",
    "mean_write_fps",
    "mean_cpu_percent",
    "peak_cpu_percent",
    "rss_mb",
    "soc_temp_c",
    "saved_frame_deficit",
    "shutdown_seconds",
    "imu_hz",
    "jitter_p99_ms",
    "frame_jitter_p50_ns",
    "frame_jitter_p95_ns",
    "frame_jitter_p99_ns",
    "camera_delta_jitter_ns",
    "mean_frame_queue",
    "max_frame_queue",
    "mean_sensor_queue",
    "sensors_dropped",
    "imu_fifo_overflows",
]

# Default control variant for each profile. Unknown profiles use the first
# variant in sorted order.
DEFAULT_CONTROLS = {
    "sync-estimator": "raw",
    "imu-fifo": "imu_fifo=false",
    "pin-threads": "pin_threads=false",
    "queue-bypass": "queue_bypass",
    "frame-concurrency": "threads=2_buffer=1000",
    "runtime-backend": "python",
    "cpu-pinning": "unpinned",
    "storage-backend": "directory",
}

METRIC_HEADINGS = {
    "effective_output_mib_s": "Throughput (MiB/s)",
    "sustained_write_mib_s": "Sustained write (MiB/s)",
    "drop_rate_percent": "Drop rate (%)",
    "mean_enqueue_fps": "Enqueue rate (frame/s)",
    "mean_write_fps": "Write rate (frame/s)",
    "mean_cpu_percent": "Mean CPU (%)",
    "peak_cpu_percent": "Peak CPU (%)",
    "rss_mb": "Mean RSS (MiB)",
    "soc_temp_c": "SoC temperature (C)",
    "saved_frame_deficit": "Frame deficit (frames)",
    "shutdown_seconds": "Shutdown (s)",
    "imu_hz": "IMU rate (Hz)",
    "jitter_p99_ms": "IMU jitter p99 (ms)",
    "frame_jitter_p50_ns": "Frame jitter p50 (ns)",
    "frame_jitter_p95_ns": "Frame jitter p95 (ns)",
    "frame_jitter_p99_ns": "Frame jitter p99 (ns)",
    "camera_delta_jitter_ns": "Camera jitter (ns)",
    "mean_frame_queue": "Mean frame queue (frames)",
    "max_frame_queue": "Max frame queue (frames)",
    "mean_sensor_queue": "Mean sensor queue (samples)",
    "sensors_dropped": "Sensors dropped",
    "imu_fifo_overflows": "IMU FIFO overflows",
}

LOWER_IS_BETTER = {
    "drop_rate_percent",
    "mean_cpu_percent",
    "peak_cpu_percent",
    "rss_mb",
    "soc_temp_c",
    "saved_frame_deficit",
    "shutdown_seconds",
    "jitter_p99_ms",
    "frame_jitter_p50_ns",
    "frame_jitter_p95_ns",
    "frame_jitter_p99_ns",
    "camera_delta_jitter_ns",
    "mean_frame_queue",
    "max_frame_queue",
    "mean_sensor_queue",
    "sensors_dropped",
    "imu_fifo_overflows",
}


# ----------------------------------------------------------------------
# Statistics (pure Python)
# ----------------------------------------------------------------------

def quantile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile (same method as NumPy's default)."""
    data = sorted(float(v) for v in values)
    if not data:
        raise ValueError("quantile of empty data")
    if len(data) == 1:
        return data[0]
    pos = (len(data) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return data[lo]
    frac = pos - lo
    return data[lo] * (1.0 - frac) + data[hi] * frac


def median(values: Sequence[float]) -> float:
    return quantile(values, 0.5)


def median_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> Tuple[float, float]:
    """Percentile bootstrap confidence interval for the median."""
    data = [float(v) for v in values]
    if not data:
        return (float("nan"), float("nan"))
    if len(data) == 1:
        return (data[0], data[0])
    rng = random.Random(seed)
    n = len(data)
    boots = []
    for _ in range(max(1, int(n_boot))):
        sample = [data[rng.randrange(n)] for _ in range(n)]
        sample.sort()
        mid = n // 2
        if n % 2:
            boots.append(sample[mid])
        else:
            boots.append(0.5 * (sample[mid - 1] + sample[mid]))
    boots.sort()
    alpha = (1.0 - level) / 2.0
    lo_idx = max(0, min(len(boots) - 1, int(math.floor(alpha * len(boots)))))
    hi_idx = max(
        0, min(len(boots) - 1, int(math.ceil((1.0 - alpha) * len(boots))) - 1)
    )
    return (boots[lo_idx], boots[hi_idx])


def descriptive(values: Sequence[float], n_boot: int = 2000, seed: int = 0):
    data = [float(v) for v in values]
    q1 = quantile(data, 0.25)
    q3 = quantile(data, 0.75)
    med = quantile(data, 0.5)
    ci_lo, ci_hi = median_ci(data, n_boot=n_boot, seed=seed)
    return {
        "n": len(data),
        "median": med,
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "mean": statistics.fmean(data) if data else float("nan"),
        "std": statistics.stdev(data) if len(data) > 1 else 0.0,
        "min": min(data),
        "max": max(data),
    }


def _average_ranks(values: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def mann_whitney_u(x: Sequence[float], y: Sequence[float]) -> Dict[str, float]:
    """Two-sided Mann-Whitney U test with normal approximation and ties.

    Returns ``u``, ``z``, and ``p``. For very small samples without ties the
    normal approximation is less exact; report ``n`` alongside it.
    """
    x = [float(v) for v in x]
    y = [float(v) for v in y]
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return {"u": float("nan"), "z": float("nan"), "p": 1.0}
    combined = x + y
    ranks = _average_ranks(combined)
    r1 = sum(ranks[:n1])
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1
    u = min(u1, u2)
    n = n1 + n2
    # Tie correction term: sum(t^3 - t) over tie group sizes.
    counts: Dict[float, int] = {}
    for value in combined:
        counts[value] = counts.get(value, 0) + 1
    tie_term = sum(t ** 3 - t for t in counts.values() if t > 1)
    if n > 1:
        variance = (n1 * n2 / 12.0) * (
            (n + 1.0) - tie_term / (n * (n - 1.0))
        )
    else:
        variance = 0.0
    if variance <= 0.0:
        return {"u": u, "z": 0.0, "p": 1.0}
    mean_u = n1 * n2 / 2.0
    diff = u1 - mean_u
    # Continuity correction toward the mean.
    if diff > 0:
        diff -= 0.5
    elif diff < 0:
        diff += 0.5
    z = diff / math.sqrt(variance)
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return {"u": u, "z": z, "p": min(1.0, max(0.0, p))}


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    """Cliff's delta: P(x > y) - P(x < y). Range [-1, 1]."""
    x = [float(v) for v in x]
    y = [float(v) for v in y]
    if not x or not y:
        return float("nan")
    greater = 0
    less = 0
    for a in x:
        for b in y:
            if a > b:
                greater += 1
            elif a < b:
                less += 1
    return (greater - less) / (len(x) * len(y))


def effect_size_label(delta: float) -> str:
    if delta is None or math.isnan(delta):
        return "n/a"
    magnitude = abs(delta)
    if magnitude < 0.147:
        return "negligible"
    if magnitude < 0.33:
        return "small"
    if magnitude < 0.474:
        return "medium"
    return "large"


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values, preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(
        enumerate(p_values), key=lambda pair: (pair[1], pair[0])
    )
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (idx, p) in enumerate(indexed):
        value = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, value)
        adjusted[idx] = running_max
    return adjusted


# ----------------------------------------------------------------------
# Loading and analysis
# ----------------------------------------------------------------------

def load_rows(path: Path) -> Tuple[List[Dict[str, str]], List[str]]:
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        rows = []
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        fields = list(rows[0].keys()) if rows else []
        return rows, fields
    with open(path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return rows, list(reader.fieldnames or [])


def _to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null", ""}:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def choose_metrics(rows: List[Dict[str, Any]], fields: List[str]) -> List[str]:
    present = []
    for metric in CURATED_METRICS:
        if metric in fields:
            present.append(metric)
    if present:
        return present
    skip = {
        "timestamp_utc", "trial", "profile", "variant", "stress", "status",
        "error", "data_dir", "threads", "buffer_size",
    }
    metrics = []
    for field in fields:
        if field in skip:
            continue
        values = [_to_float(row.get(field)) for row in rows]
        numeric = [v for v in values if v is not None]
        if numeric:
            metrics.append(field)
    return metrics


def _resolve_control(
    variant: str, default_control: Optional[str], by_variant: Dict[str, Any]
) -> Optional[str]:
    """Pick the matched control variant for one variant in a profile.

    Supports plain controls (``unpinned``), colon groups
    (``unpinned:cpp`` for ``pipeline:cpp``), and underscore groups
    (``cpp_unpinned`` or ``unpinned_cpp``).
    """
    if default_control in by_variant:
        return default_control if variant != default_control else None
    if not default_control:
        return None
    candidates: List[str] = []
    if ":" in variant:
        group = variant.rsplit(":", 1)[1]
        candidates.extend([
            f"{default_control}:{group}", f"{group}:{default_control}",
        ])
    if "_" in variant:
        prefix, _, suffix = variant.partition("_")
        if prefix and prefix != default_control:
            candidates.append(f"{prefix}_{default_control}")
        if suffix and suffix != default_control:
            candidates.append(f"{default_control}_{suffix}")
    for candidate in candidates:
        if candidate == variant:
            # This variant is the matched control for its own group.
            return None
        if candidate in by_variant:
            return candidate
    available = sorted(v for v in by_variant if v != variant)
    return available[0] if available else None


def _append_comparison(
    comparisons: List[Dict[str, Any]],
    profile: str,
    metric: str,
    variant: str,
    control: str,
    by_variant: Dict[str, List[float]],
) -> None:
    values = by_variant[variant]
    control_values = by_variant[control]
    test = mann_whitney_u(values, control_values)
    delta = cliffs_delta(values, control_values)
    comparisons.append({
        "profile": profile,
        "metric": metric,
        "variant": variant,
        "control": control,
        "n_variant": len(values),
        "n_control": len(control_values),
        "median_variant": median(values),
        "median_control": median(control_values),
        "cliffs_delta": delta,
        "effect_size": effect_size_label(delta),
        "p_raw": test["p"],
        "u": test["u"],
        "direction": (
            "lower_is_better"
            if metric in LOWER_IS_BETTER
            else "higher_is_better"
        ),
    })


def analyze(
    rows: List[Dict[str, Any]],
    metrics: Optional[Sequence[str]] = None,
    fields: Optional[Sequence[str]] = None,
    controls: Optional[Dict[str, str]] = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Compute descriptive stats, comparisons, and adjusted p-values."""
    fields = list(fields or (rows[0].keys() if rows else []))
    if metrics is None:
        metrics = choose_metrics(rows, fields)
    metrics = list(metrics)
    controls = dict(controls or {})

    # Drop failed trials.
    usable = []
    for row in rows:
        status = str(row.get("status", "")).strip().lower()
        if status in {"failed", "error", "skipped"}:
            continue
        usable.append(row)

    profiles = sorted(
        {str(row.get("profile", "")) for row in usable if row.get("profile")}
    )
    descriptors: List[Dict[str, Any]] = []
    comparisons: List[Dict[str, Any]] = []

    for metric in metrics:
        for profile in profiles:
            profile_rows = [r for r in usable if str(r.get("profile")) == profile]
            variants = sorted({str(r.get("variant", "")) for r in profile_rows})
            by_variant: Dict[str, List[float]] = {}
            for row in profile_rows:
                value = _to_float(row.get(metric))
                if value is None:
                    continue
                variant = str(row.get("variant", ""))
                by_variant.setdefault(variant, []).append(value)
            if not by_variant:
                continue
            for variant in variants:
                if variant not in by_variant:
                    continue
                stats = descriptive(
                    by_variant[variant], n_boot=n_boot,
                    seed=seed + len(descriptors),
                )
                descriptors.append({
                    "profile": profile,
                    "variant": variant,
                    "metric": metric,
                    **stats,
                })
            # Direct C++20 vs Rust head-to-head comparison. Append it before
            # the control comparisons so the Rust vs Python row stays last.
            if (
                profile == "runtime-backend"
                and "rust" in by_variant
                and "cpp" in by_variant
            ):
                _append_comparison(
                    comparisons, profile, metric, "rust", "cpp", by_variant
                )
            default_control = controls.get(profile)
            for variant in variants:
                if variant not in by_variant:
                    continue
                control = _resolve_control(variant, default_control, by_variant)
                if control is None:
                    continue
                _append_comparison(
                    comparisons, profile, metric, variant, control, by_variant
                )

    # Holm correction across all comparisons per metric.
    by_metric: Dict[str, List[int]] = {}
    for idx, item in enumerate(comparisons):
        by_metric.setdefault(item["metric"], []).append(idx)
    for _metric, indices in by_metric.items():
        p_raw = [comparisons[i]["p_raw"] for i in indices]
        p_holm = holm_adjust(p_raw)
        for idx, adjusted in zip(indices, p_holm):
            comparisons[idx]["p_holm"] = adjusted
            comparisons[idx]["significant_0.05"] = adjusted < 0.05

    return {
        "metrics": metrics,
        "profiles": profiles,
        "descriptors": descriptors,
        "comparisons": comparisons,
    }


# ----------------------------------------------------------------------
# Output tables and figures
# ----------------------------------------------------------------------

def _fmt(value: float, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.{digits}f}"


def write_tables(analysis: Dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    # Tidy descriptive CSV
    desc_fields = [
        "profile", "variant", "metric", "n", "median", "q1", "q3", "iqr",
        "ci_low", "ci_high", "mean", "std", "min", "max",
    ]
    with open(output_dir / "paper_summary.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=desc_fields, extrasaction="ignore")
        writer.writeheader()
        for row in analysis["descriptors"]:
            writer.writerow(row)

    comp_fields = [
        "profile", "metric", "variant", "control", "n_variant", "n_control",
        "median_variant", "median_control", "cliffs_delta", "effect_size",
        "u", "p_raw", "p_holm", "significant_0.05", "direction",
    ]
    with open(output_dir / "paper_comparisons.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=comp_fields, extrasaction="ignore")
        writer.writeheader()
        for row in analysis["comparisons"]:
            writer.writerow(row)

    # Markdown descriptive table (median [95% CI]) per profile.
    lines: List[str] = ["# EdgeSyncDAQ ablation: descriptive statistics", ""]
    lines.append(
        "Values are median with bootstrap 95% confidence interval "
        "in square brackets, shown as median [CI low, CI high]."
    )
    lines.append("")
    descriptors = analysis["descriptors"]
    for profile in analysis["profiles"]:
        profile_rows = [d for d in descriptors if d["profile"] == profile]
        if not profile_rows:
            continue
        metrics = [m for m in analysis["metrics"] if any(d["metric"] == m for d in profile_rows)]
        variants = []
        for row in profile_rows:
            if row["variant"] not in variants:
                variants.append(row["variant"])
        lines.append(f"## Profile: {profile}")
        lines.append("")
        header = "| Variant | " + " | ".join(metrics) + " |"
        lines.append(header)
        lines.append("|" + "---|" * (len(metrics) + 1))
        lookup = {
            (d["variant"], d["metric"]): d for d in profile_rows
        }
        for variant in variants:
            cells = []
            for metric in metrics:
                d = lookup.get((variant, metric))
                if d is None:
                    cells.append("n/a")
                else:
                    cells.append(
                        f"{_fmt(d['median'])} [{_fmt(d['ci_low'])}, "
                        f"{_fmt(d['ci_high'])}]"
                    )
            lines.append(f"| {variant} | " + " | ".join(cells) + " |")
        lines.append("")
    (output_dir / "paper_tables.md").write_text("\n".join(lines), encoding="utf-8")

    # Markdown comparison table
    comp_lines: List[str] = [
        "# EdgeSyncDAQ ablation: effect sizes and significance tests",
        "",
        "Effect size is Cliff's delta (positive: variant > control). "
        "p-values are two-sided Mann-Whitney U with Holm-Bonferroni "
        "correction across tests for each metric.",
        "",
        "| Profile | Metric | Variant vs Control | n | Cliff's delta | Effect | p (raw) | p (Holm) | Significant (0.05) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in analysis["comparisons"]:
        comp_lines.append(
            f"| {c['profile']} | {c['metric']} | {c['variant']} vs {c['control']} | "
            f"{c['n_variant']}/{c['n_control']} | {_fmt(c['cliffs_delta'], 3)} | "
            f"{c['effect_size']} | {_fmt(c['p_raw'], 4)} | "
            f"{_fmt(c['p_holm'], 4)} | "
            f"{'yes' if c['significant_0.05'] else 'no'} |"
        )
    (output_dir / "paper_comparisons.md").write_text(
        "\n".join(comp_lines) + "\n", encoding="utf-8"
    )

    # LaTeX camera-ready descriptive tables (booktabs format)
    tex_specials = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
        "$": r"\$",
        "{": r"\{",
        "}": r"\}",
    }

    def _tex_escape(text: str) -> str:
        # Single pass so braces from earlier escapes are not escaped again.
        return "".join(tex_specials.get(char, char) for char in str(text))

    def _metric_heading(metric: str) -> str:
        label = METRIC_HEADINGS.get(metric, metric.replace("_", " "))
        return _tex_escape(label)

    tex_lines: List[str] = [
        r"% Auto-generated by benchmarks/paper_analysis.py",
        r"% Requires \usepackage{booktabs}",
        "",
    ]
    for profile in analysis["profiles"]:
        profile_rows = [d for d in descriptors if d["profile"] == profile]
        if not profile_rows:
            continue
        p_metrics = [m for m in analysis["metrics"] if any(d["metric"] == m for d in profile_rows)][:6]
        variants = []
        for row in profile_rows:
            if row["variant"] not in variants:
                variants.append(row["variant"])
        lookup = {(d["variant"], d["metric"]): d for d in profile_rows}
        col_spec = "l" + "r" * len(p_metrics)
        tex_lines.append(r"\begin{table}[t]")
        tex_lines.append(r"\centering")
        tex_lines.append(
            rf"\caption{{EdgeSyncDAQ ablation: {_tex_escape(profile)} "
            rf"(median [95\% CI]).}}"
        )
        tex_lines.append(
            rf"\label{{tab:ablation_{profile.replace('-', '_')}}}"
        )
        tex_lines.append(r"\begin{tabular}{" + col_spec + "}")
        tex_lines.append(r"\toprule")
        tex_lines.append("Variant & " + " & ".join(_metric_heading(m) for m in p_metrics) + r" \\")
        tex_lines.append(r"\midrule")
        for variant in variants:
            cells = []
            for metric in p_metrics:
                d = lookup.get((variant, metric))
                if d is None:
                    cells.append("n/a")
                else:
                    cells.append(f"{_fmt(d['median'], 2)} [{_fmt(d['ci_low'], 2)}, {_fmt(d['ci_high'], 2)}]")
            tex_lines.append(_tex_escape(variant) + " & " + " & ".join(cells) + r" \\")
        tex_lines.append(r"\bottomrule")
        tex_lines.append(r"\end{tabular}")
        tex_lines.append(r"\end{table}")
        tex_lines.append("")
    (output_dir / "paper_tables.tex").write_text("\n".join(tex_lines), encoding="utf-8")


def write_figures(analysis: Dict[str, Any], output_dir: Path) -> List[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception as exc:
        print(f"[paper_analysis] Figures skipped (matplotlib/numpy missing: {exc})")
        return []
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    written: List[str] = []
    descriptors = analysis["descriptors"]
    profiles = analysis["profiles"]
    if not profiles:
        return written
    for metric in analysis["metrics"]:
        rows = [d for d in descriptors if d["metric"] == metric]
        if not rows:
            continue
        fig, axes = plt.subplots(
            1, len(profiles),
            figsize=(3.6 * max(1, len(profiles)), 3.8),
            squeeze=False,
        )
        axes = axes[0]
        for ax, profile in zip(axes, profiles):
            prows = [d for d in rows if d["profile"] == profile]
            if not prows:
                ax.set_visible(False)
                continue
            variants = [d["variant"] for d in prows]
            medians = [d["median"] for d in prows]
            lows = [
                max(0.0, d["median"] - d["ci_low"])
                if math.isfinite(d["median"] - d["ci_low"]) else 0.0
                for d in prows
            ]
            highs = [
                max(0.0, d["ci_high"] - d["median"])
                if math.isfinite(d["ci_high"] - d["median"]) else 0.0
                for d in prows
            ]
            x = np.arange(len(variants))
            ax.bar(x, medians, color="#4C78A8")
            ax.errorbar(
                x, medians, yerr=[lows, highs], fmt="none",
                ecolor="#222222", capsize=3, linewidth=1.2,
            )
            ax.set_xticks(x)
            ax.set_xticklabels(variants, rotation=45, ha="right", fontsize=7)
            ax.set_title(profile, fontsize=9)
            ax.set_ylabel(METRIC_HEADINGS.get(metric, metric), fontsize=8)
            ax.tick_params(axis="y", labelsize=7)
            ax.grid(axis="y", alpha=0.25)
        fig.suptitle(
            f"{METRIC_HEADINGS.get(metric, metric)} "
            "(median and bootstrap 95% CI)",
            fontsize=10,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        safe_metric = "".join(
            ch if ch.isalnum() or ch in "._-" else "_" for ch in metric
        )
        path = figures_dir / f"fig_{safe_metric}.png"
        fig.savefig(path, dpi=200)
        plt.close(fig)
        written.append(str(path))
    return written


def write_session_index(rows: List[Dict[str, Any]], output_dir: Path) -> None:
    if not rows or "data_dir" not in rows[0]:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "session_index.csv"
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["profile", "variant", "trial", "data_dir", "exists"])
        for row in rows:
            data_dir = row.get("data_dir")
            writer.writerow([
                row.get("profile", ""),
                row.get("variant", ""),
                row.get("trial", ""),
                data_dir,
                bool(data_dir and Path(str(data_dir)).is_dir()),
            ])


def find_default_input(results_dir: Path) -> Path:
    candidates = [
        results_dir / "ablation_results_reviewed.csv",
        results_dir / "ablation_results_reviewed.jsonl",
        results_dir / "ablation_results.csv",
        results_dir / "ablation_results.jsonl",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No results file found in {results_dir} "
        "(expected ablation_results_reviewed.csv)"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Headless analysis for EdgeSyncDAQ ablation results."
    )
    parser.add_argument(
        "--input", default=None,
        help="Results CSV or JSONL file (default: newest reviewed file in benchmarks/results).",
    )
    parser.add_argument(
        "--results-dir", default=str(DEFAULT_RESULTS_DIR),
        help="Folder with result files (default: benchmarks/results).",
    )
    parser.add_argument(
        "--output", default=str(DEFAULT_OUTPUT_DIR),
        help="Output folder for tables and figures (default: benchmarks/paper).",
    )
    parser.add_argument(
        "--metrics", default=None,
        help="Comma-separated metric columns (default: curated list or all numeric).",
    )
    parser.add_argument(
        "--control", action="append", default=[],
        help="Override control variant as PROFILE=VARIANT (repeatable).",
    )
    parser.add_argument(
        "--bootstrap", type=int, default=2000,
        help="Bootstrap resamples for the median CI (default 2000).",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Random seed for bootstrap CIs (default 0).",
    )
    parser.add_argument(
        "--no-figures", action="store_true",
        help="Skip figure generation.",
    )
    args = parser.parse_args(argv)

    input_path = Path(args.input) if args.input else find_default_input(
        Path(args.results_dir)
    )
    rows, fields = load_rows(input_path)
    controls = dict(DEFAULT_CONTROLS)
    for item in args.control:
        if "=" in item:
            profile, variant = item.split("=", 1)
            controls[profile.strip()] = variant.strip()
    metrics = None
    if args.metrics:
        metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    analysis = analyze(
        rows, metrics=metrics, fields=fields, controls=controls,
        n_boot=args.bootstrap, seed=args.seed,
    )
    output_dir = Path(args.output)
    write_tables(analysis, output_dir)
    write_session_index(rows, output_dir)
    figures: List[str] = []
    if not args.no_figures:
        try:
            figures = write_figures(analysis, output_dir)
        except Exception as exc:
            print(f"[paper_analysis] Figure generation failed: {exc}")
    summary = {
        "input": str(input_path),
        "output": str(output_dir),
        "rows": len(rows),
        "profiles": analysis["profiles"],
        "metrics": analysis["metrics"],
        "descriptors": len(analysis["descriptors"]),
        "comparisons": len(analysis["comparisons"]),
        "figures": figures,
    }
    (output_dir / "analysis_manifest.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"Analyzed {len(rows)} rows from {input_path}: "
        f"{len(analysis['descriptors'])} descriptive rows, "
        f"{len(analysis['comparisons'])} comparisons, "
        f"{len(figures)} figures -> {output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
