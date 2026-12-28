"""Plot ablation metrics from original or reviewed recorder experiments.

Usage:
    python benchmarks/plot_ablation.py
    python benchmarks/plot_ablation.py --input benchmarks/results/ablation_results_reviewed.csv
    python benchmarks/plot_ablation.py --input benchmarks/results/ablation_results.csv --output benchmarks/plots

Plots summarize measured values, including total bytes saved per run.
These plots do not validate acquisition/drop accounting.
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use('Agg')  # Compatible with headless Raspberry Pi sessions.
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / 'results'
PLOTS_DIR = HERE / 'plots'

METRICS = [
    ('total_bytes_saved', 'Total data saved per run (bytes)', 'bytes', 'context'),
    ('total_mib_saved', 'Total data saved per run (MiB)', 'MiB', 'context'),
    ('drop_rate_percent', 'Frame queue drop rate', '%', 'lower'),
    ('mean_frame_queue', 'Mean frame queue backlog', 'frames', 'lower'),
    ('effective_output_mib_s', 'Effective output data rate', 'MiB/s', 'higher'),
    ('sustained_write_mib_s', 'Sustained write rate (incl. shutdown)', 'MiB/s', 'higher'),
    ('mean_write_fps', 'Mean reported frame write rate', 'frames/s', 'higher'),
    ('mean_enqueue_fps', 'Mean reported frame enqueue rate', 'frames/s', 'higher'),
    ('mean_cpu_percent', 'Mean CPU usage', '%', 'lower'),
    ('shutdown_seconds', 'Collector shutdown time', 's', 'lower'),
    ('saved_frame_deficit', 'Queued minus files on disk', 'frames', 'zero'),
    ('mean_sensor_queue', 'Mean sensor queue backlog', 'samples', 'lower'),
]

ALIASES = {
    'avg_queue_backlog': 'mean_frame_queue',
    'write_bandwidth_mbs': 'effective_output_mib_s',
    'avg_write_fps': 'mean_write_fps',
    'avg_enqueue_fps': 'mean_enqueue_fps',
    'avg_cpu_percent': 'mean_cpu_percent',
}


def load_results(path, include_unverified=False, exclude_status=None):
    df = pd.read_csv(path)
    for old, new in ALIASES.items():
        if new not in df and old in df:
            df[new] = df[old]
    for name in ('threads', 'buffer_size'):
        if name not in df:
            raise ValueError(f'Missing required column {name!r} in {path}')
        df[name] = pd.to_numeric(df[name], errors='coerce')
    df = df.dropna(subset=['threads', 'buffer_size']).copy()
    if df.empty:
        raise ValueError('No rows have valid thread and buffer settings')
    if 'status' in df:
        status_counts = df['status'].fillna('missing').value_counts().to_dict()
        print('Run statuses:', status_counts)
        allowed = ['ok', 'verify_drops']
        if include_unverified:
            allowed.append('verify_frame_count')
        excluded_statuses = set(exclude_status or [])
        allowed_set = set(allowed) - excluded_statuses
        rejected = ~df['status'].isin(allowed_set)
        if rejected.any():
            rejected_counts = (
                df.loc[rejected, 'status'].fillna('missing')
                .value_counts().to_dict()
            )
            print(
                f'Excluding {int(rejected.sum())} run(s): '
                f'{rejected_counts}'
            )
            df = df.loc[~rejected].copy()
    if df.empty:
        raise ValueError('No eligible runs remain after filtering. Consider --include-unverified, after auditing.')
    # For older output, recover storage size from exact byte count if available.
    if 'total_mib_saved' not in df and 'total_bytes_saved' in df:
        df['total_mib_saved'] = pd.to_numeric(df['total_bytes_saved'], errors='coerce') / (1024 ** 2)
    if 'total_bytes_saved' not in df and 'total_mib_saved' in df:
        print('Note: total_bytes_saved is absent; bytes cannot be recovered exactly from rounded MiB values.')
    for key, *_ in METRICS:
        if key in df:
            df[key] = pd.to_numeric(df[key], errors='coerce').replace([np.inf, -np.inf], np.nan)
    return df


def heatmap(df, key, title, units, output_path):
    def fmt(value):
        if key == "total_bytes_saved":
            return f"{value:,.0f}"
        if key == "total_mib_saved":
            return f"{value:,.1f}"
        return f"{value:.2f}"
    stats = df.groupby(['threads', 'buffer_size'])[key].agg(['mean', 'std', 'count'])
    mean = stats['mean'].unstack('buffer_size')
    counts = stats['count'].unstack('buffer_size').reindex(index=mean.index, columns=mean.columns)
    sd = stats['std'].unstack('buffer_size').reindex(index=mean.index, columns=mean.columns)
    if 'status' in df:
        drop_cells = (
            df.assign(_drops=df['status'] == 'verify_drops')
            .groupby(['threads', 'buffer_size'])['_drops']
            .any()
            .unstack('buffer_size')
            .reindex(index=mean.index, columns=mean.columns)
            .fillna(False)
        )
        frame_count_cells = (
            df.assign(_fc=df['status'] == 'verify_frame_count')
            .groupby(['threads', 'buffer_size'])['_fc']
            .any()
            .unstack('buffer_size')
            .reindex(index=mean.index, columns=mean.columns)
            .fillna(False)
        )
    else:
        drop_cells = pd.DataFrame(
            False, index=mean.index, columns=mean.columns
        )
        frame_count_cells = pd.DataFrame(
            False, index=mean.index, columns=mean.columns
        )
    values = np.ma.masked_invalid(mean.to_numpy(dtype=float))
    cmap = plt.get_cmap('viridis').copy()
    cmap.set_bad('#e5e5e5')
    fig, ax = plt.subplots(figsize=(max(7.5, len(mean.columns) * 1.5), max(5, len(mean.index) * 0.9 + 2)))
    image = ax.imshow(values, cmap=cmap, aspect='auto')
    # A uniform matrix makes vmin == vmax; Normalize maps every value to the
    # same color. Pick text contrast from the real rendered color instead of
    # a normalized threshold, so that case stays readable.
    fig.colorbar(image, ax=ax, label=units)
    ax.set_xticks(range(len(mean.columns)), labels=[f'{v:g}' for v in mean.columns])
    ax.set_yticks(range(len(mean.index)), labels=[f'{v:g}' for v in mean.index])
    ax.set_xlabel('Sensor write buffer size (samples)')
    ax.set_ylabel('Frame saver threads')
    ax.set_title(title)
    for i in range(len(mean.index)):
        for j in range(len(mean.columns)):
            m = mean.iat[i, j]
            n = counts.iat[i, j]
            if not np.isfinite(m) or pd.isna(n) or n == 0:
                label = 'N/A'
            elif n > 1 and np.isfinite(sd.iat[i, j]):
                label = f'{fmt(m)}\n±{fmt(sd.iat[i,j])} (n={int(n)})'
            else:
                label = f'{fmt(m)}\n(n={int(n)})'
            if bool(drop_cells.iat[i, j]):
                label += '\n*drops*'
            if bool(frame_count_cells.iat[i, j]):
                label += '\n*frame_count*'
            if np.isfinite(m):
                rgba = image.cmap(image.norm(m))
                luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                text_color = 'black' if luminance > 0.5 else 'white'
            else:
                text_color = 'black'
            ax.text(j, i, label, ha='center', va='center', fontsize=8,
                    color=text_color)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('Saved', output_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, help='Ablation CSV path (auto-detect by default)')
    parser.add_argument('--output', type=Path, default=PLOTS_DIR)
    parser.add_argument('--include-unverified', action='store_true',
                        help='Also include verify_frame_count runs, but not failed/unsafe runs')
    parser.add_argument('--exclude-status', nargs='*', default=[],
                        help='Status values to exclude in addition to the defaults')
    args = parser.parse_args()
    if args.input:
        infile = args.input
    else:
        infile = next((p for p in [RESULTS_DIR / 'ablation_results_reviewed.csv', RESULTS_DIR / 'ablation_results.csv'] if p.is_file()), None)
        if infile is None:
            parser.error(f'No results CSV found in {RESULTS_DIR}. Pass --input PATH.')
    args.output.mkdir(parents=True, exist_ok=True)
    df = load_results(
        infile, args.include_unverified, args.exclude_status
    )
    print(f'Reading {len(df)} eligible runs from {infile}')
    summary_parts = []
    for key, title, unit, _direction in METRICS:
        if key not in df or df[key].notna().sum() == 0:
            print(f'Skipping {key}: metric unavailable')
            continue
        summary = df.groupby(['threads', 'buffer_size'])[key].agg(['count', 'mean', 'std', 'min', 'max']).reset_index()
        summary.insert(2, 'metric', key)
        summary_parts.append(summary)
        heatmap(df, key, title, unit, args.output / f'{key}.png')
    if summary_parts:
        pd.concat(summary_parts, ignore_index=True).to_csv(args.output / 'ablation_summary.csv', index=False)
        print('Saved', args.output / 'ablation_summary.csv')
    else:
        raise ValueError('None of the supported metric columns were present')
    print('Reminder: compare only verified runs and review SD/count before drawing conclusions.')


if __name__ == '__main__':
    main()
