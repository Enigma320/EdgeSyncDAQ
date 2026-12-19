import time

def main():
    print("=" * 72)
    print("Demonstration: time.time_ns() vs time.time() for timestamps")
    print("=" * 72)

    # ---- 1. Raw values -------------------------------------------------
    t_sec = time.time()          # float, seconds
    t_ns  = time.time_ns()       # int, nanoseconds

    print(f"\n[1] Raw values")
    print(f"    time.time()      = {t_sec!r}   (type={type(t_sec).__name__})")
    print(f"    time.time_ns()   = {t_ns!r}   (type={type(t_ns).__name__})")

    # ---- 2. The bug: formatting ns with :.9f ---------------------------
    print(f"\n[2] What your code writes to CSV (BUG)")
    # This is exactly what data_writer.py does:
    broken_line = f"{t_ns:.9f},0.123456\n"
    correct_line = f"{t_sec:.9f},0.123456\n"
    print(f"    broken  : {broken_line.strip()}")
    print(f"    correct : {correct_line.strip()}")

    # ---- 3. Magnitude comparison --------------------------------------
    print(f"\n[3] Magnitude comparison")
    print(f"    broken  ts (nanoseconds) : {t_ns}")
    print(f"    correct ts (seconds)     : {t_sec:.9f}")
    print(f"    ratio broken/correct     : {t_ns / t_sec:.1f}x  (≈1e9, i.e. off by billions)")

    # ---- 4. Simulated bad vs fixed outlier flow ------------------------
    print(f"\n[4] Simulated outlier queue items")
    delta = 42.123456  # pretend delta value

    # BUG version (what your code does today):
    ts_bug = time.time_ns()
    # FIX version #1: use time.time()
    ts_fix1 = time.time()
    # FIX version #2: convert ns -> seconds
    ts_fix2 = time.time_ns() / 1e9

    print(f"    bug   -> ('delta0_outlier', {delta}, {ts_bug})")
    print(f"    fix1  -> ('delta0_outlier', {delta}, {ts_fix1!r})")
    print(f"    fix2  -> ('delta0_outlier', {delta}, {ts_fix2!r})")

    # ---- 5. Show what CSV lines look like ------------------------------
    print(f"\n[5] CSV lines as data_writer.py would emit them")
    print(f"    BUG  delta0_outliers.csv : {ts_bug:.9f},{delta:.6f}")
    print(f"    FIX  delta0_outliers.csv : {ts_fix1:.9f},{delta:.6f}")

    # ---- 6. Show why join/merge breaks ---------------------------------
    print(f"\n[6] Cross-file join sanity check")
    # Pretend delta0.csv (normal, in seconds) and delta0_outliers.csv
    delta0_row_ts = t_sec              # normal file uses seconds
    outlier_ts_bug = ts_bug            # outlier file uses ns
    outlier_ts_fix = ts_fix1           # outlier file fixed to seconds

    print(f"    delta0.csv        ts = {delta0_row_ts:.9f}")
    print(f"    outlier (BUG)     ts = {outlier_ts_bug:.9f}  "
          f"-> diff = {outlier_ts_bug - delta0_row_ts:.3f} s  (nonsense)")
    print(f"    outlier (FIX)     ts = {outlier_ts_fix:.9f}  "
          f"-> diff = {outlier_ts_fix - delta0_row_ts:.6f} s  (sane)")

    # ---- 7. Precision loss demonstration -------------------------------
    print(f"\n[7] Sub-second precision loss (ns int already lost sub-ns)")
    for _ in range(3):
        ns = time.time_ns()
        sec = ns / 1e9
        print(f"    ns={ns}  ->  formatted as :.9f  ->  {ns:.9f}   (wrong)")
        print(f"                          seconds   ->  {sec:.9f}   (right)")

    print("\nDone.\n")

if __name__ == "__main__":
    main()