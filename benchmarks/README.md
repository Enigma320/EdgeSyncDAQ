# Benchmarking suite

This folder holds every ablation tool and its output in one place.

| Path | Purpose |
| :--- | :--- |
| `run_ablation.py` | Basic factorial runner (frame saver threads × sensor write buffer size). |
| `run_ablation_reviewed_with_bytes.py` | Randomized, multi-trial runner with disk verification. Keeps recordings. |
| `plot_ablation.py` | Seaborn heatmaps for the basic runner output. |
| `plot_ablation_with_bytes.py` | Headless Matplotlib heatmaps and summary statistics. |
| `results/` | Ablation results (`ablation_results*.csv`, `.jsonl`). |
| `plots/` | Generated heatmaps and `ablation_summary.csv`. |

The scripts write to `results/` and `plots/` inside this folder, so you can run them from any directory.

## Run

```bash
# Basic sweep, 16 runs of 60 seconds each
python3 benchmarks/run_ablation.py

# Randomized sweep with 3 trials per cell, writes results/ablation_results_reviewed.csv
python3 benchmarks/run_ablation_reviewed_with_bytes.py

# Plots for the reviewed results
python3 benchmarks/plot_ablation_with_bytes.py
```

The runners need the full hardware. `run_ablation.py` deletes the recording of each run after it reads the diagnostics. The reviewed runner keeps the recordings so it can compare queued frames with files on disk.

Plot the reviewed results only if the run status is `ok` or the run passed a manual check. Use `--include-unverified` to keep `verify_frame_count` runs.
