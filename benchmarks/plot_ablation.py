from pathlib import Path

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
RESULTS_CSV = HERE / "results" / "ablation_results.csv"
PLOTS_DIR = HERE / "plots"

# Load the results
df = pd.read_csv(RESULTS_CSV)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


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


# 1. Frame Drop Rate
make_heatmap(
    df,
    "drop_rate_percent",
    "Frame Drop Rate (%)",
    "Sensor Write Buffer Size",
    "Reds",
    ".2f",
)
plt.savefig(PLOTS_DIR / "ablation_drop_rate.png", dpi=300)
plt.show()


# 2. Queue Backlog
make_heatmap(
    df,
    "avg_queue_backlog",
    "Average Frame Queue Backlog",
    "Sensor Write Buffer Size",
    "Blues",
    ".1f",
)
plt.savefig(PLOTS_DIR / "ablation_queue_backlog.png", dpi=300)
plt.show()


# 3. Data Throughput
make_heatmap(
    df,
    "write_bandwidth_mbs",
    "Stored Data Throughput (MB/s)",
    "Sensor Write Buffer Size",
    "Greens",
    ".1f",
)
plt.savefig(PLOTS_DIR / "ablation_write_throughput.png", dpi=300)
plt.show()


print("Heatmaps saved:")
print(f"  {PLOTS_DIR / 'ablation_drop_rate.png'}")
print(f"  {PLOTS_DIR / 'ablation_queue_backlog.png'}")
print(f"  {PLOTS_DIR / 'ablation_write_throughput.png'}")
