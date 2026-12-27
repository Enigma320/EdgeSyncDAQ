# Benchmarking suite

This folder holds every ablation tool and its output in one place.

| Path | Purpose |
| :--- | :--- |
| `run_ablation.py` | Randomized, multi-trial runner with disk verification. Keeps recordings. Supports architectural profiles and an optional stressor. |
| `plot_ablation.py` | Headless Matplotlib heatmaps and summary statistics. |
| `results/` | Ablation results (`ablation_results*.csv`, `.jsonl`). |
| `plots/` | Generated heatmaps and `ablation_summary.csv`. |

The scripts write to `results/` and `plots/` inside this folder, so you can run them from any directory.

## Run

```bash
# Run one profile with 3 trials per cell
python3 benchmarks/run_ablation.py --profile frame-concurrency --trials 3

# Run all architectural profiles
python3 benchmarks/run_ablation.py --profile all

# Run one profile with a reproducible CPU/I/O stressor
python3 benchmarks/run_ablation.py --profile pin-threads --stress

# Plots for the reviewed results
python3 benchmarks/plot_ablation.py
```

The runners need the full hardware. `run_ablation.py` keeps the recordings so it can compare queued frames with files on disk.

Plot the reviewed results only if the run status is `ok` or the run passed a manual check. Use `--include-unverified` to keep `verify_frame_count` runs.
