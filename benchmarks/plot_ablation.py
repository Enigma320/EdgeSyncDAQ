"""Plot heatmaps from the basic ablation results."""

from pathlib import Path

import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS_CSV = HERE / "results" / "ablation_results.csv"
PLOTS_DIR = HERE / "plots"


def make_heatmap(df, value_column, title, x_label, color_map, value_format):
    """Create one heatmap for one ablation metric."""
    pivot = df.pivot_table(
        index="threads",
        columns="buffer_size",
        values=value_column,
        aggfunc="mean",
    )

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=value_format,
        cmap=color_map,
        cbar_kws={"label": value_column},
    )
    plt.title(title)
    plt.xlabel(x_label)
    plt.ylabel("Num Frame Saver Threads")
    plt.tight_layout()


def main():
    """Load results and save the three heatmap files."""
    df = pd.read_csv(RESULTS_CSV)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    plots = (
        (
            "drop_rate_percent",
            "Frame Drop Rate (%)",
            "Sensor Write Buffer Size",
            "Reds",
            ".2f",
            "ablation_drop_rate.png",
        ),
        (
            "avg_queue_backlog",
            "Average Frame Queue Backlog",
            "Sensor Write Buffer Size",
            "Blues",
            ".1f",
            "ablation_queue_backlog.png",
        ),
        (
            "write_bandwidth_mbs",
            "Stored Data Throughput (MB/s)",
            "Sensor Write Buffer Size",
            "Greens",
            ".1f",
            "ablation_write_throughput.png",
        ),
    )
    for column, title, x_label, color_map, value_format, filename in plots:
        make_heatmap(df, column, title, x_label, color_map, value_format)
        plt.savefig(PLOTS_DIR / filename, dpi=300)
        plt.close()

    print("Heatmaps saved:")
    for *_, filename in plots:
        print(f"  {PLOTS_DIR / filename}")


if __name__ == "__main__":
    main()
