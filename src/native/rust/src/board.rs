//! Raspberry Pi 5 SoC temperature, CPU, and memory telemetry.

use std::fs;

const HIL_BOARD_TEMP_BASE_C: f64 = 44.0;
const HIL_BOARD_TEMP_SLOPE: f64 = 0.5;
const HIL_BOARD_TEMP_WAVE_AMPLITUDE: f64 = 0.25;
const HIL_BOARD_TEMP_WAVE_FREQUENCY: f64 = 0.7;
const HIL_BOARD_CPU_UTIL_BASE: f64 = 32.0;
const HIL_BOARD_CPU_UTIL_AMPLITUDE: f64 = 5.0;
const HIL_BOARD_CPU_UTIL_FREQUENCY: f64 = 0.3;
const HIL_BOARD_PER_CORE: [f64; 4] = [8.5, 9.0, 7.5, 8.0];
const HIL_BOARD_CPU_FREQ_BASE_MHZ: f64 = 1500.0;
const HIL_BOARD_CPU_FREQ_STEP_MHZ: f64 = 10.0;
const HIL_BOARD_CPU_FREQ_MOD: u64 = 5;
const HIL_BOARD_THROTTLED: &str = "0x0";
const HIL_BOARD_IOWAIT: f64 = 0.10;
const HIL_BOARD_DIRTY_MOD: u64 = 16;
const HIL_BOARD_WRITEBACK_MOD: u64 = 8;

/// One 1 Hz board telemetry sample.
#[derive(Clone, Debug, Default)]
pub struct BoardSample {
    /// Sample timestamp in epoch nanoseconds.
    pub ts_ns: i64,
    /// SoC temperature in degrees Celsius.
    pub temp_c: f64,
    /// Aggregate CPU utilisation percentage.
    pub cpu_util: f64,
    /// Per-core utilisation percentages.
    pub per_core: [f64; 4],
    /// CPU frequency in megahertz.
    pub cpu_freq_mhz: f64,
    /// Throttling status text.
    pub throttled: String,
    /// I/O wait percentage.
    pub iowait: f64,
    /// Dirty page cache kilobytes.
    pub dirty_kb: u64,
    /// Writeback page cache kilobytes.
    pub writeback_kb: u64,
}

#[derive(Clone, Copy, Default)]
struct ProcStatSample {
    total: u64,
    iowait: u64,
    idle_all: u64,
}

/// Apply temperature and CPU monitor flags to one board sample.
pub fn apply_flags(
    mut sample: BoardSample,
    enable_board_temperature: bool,
    enable_cpu_monitor: bool,
) -> BoardSample {
    if !enable_board_temperature {
        sample.temp_c = 0.0;
    }
    if !enable_cpu_monitor {
        sample.cpu_util = 0.0;
        sample.per_core = [0.0; 4];
        sample.cpu_freq_mhz = 0.0;
        sample.throttled = "0x0".into();
        sample.iowait = 0.0;
        sample.dirty_kb = 0;
        sample.writeback_kb = 0;
    }
    sample
}

/// Reads Linux telemetry files into deterministic samples.
pub struct BoardHandler {
    have_previous: bool,
    previous_total: [u64; 5],
    previous_idle: [u64; 4],
}

impl BoardHandler {
    /// Create a handler with no previous CPU counters.
    pub fn new() -> Self {
        Self {
            have_previous: false,
            previous_total: [0; 5],
            previous_idle: [0; 4],
        }
    }

    /// Build a deterministic HIL telemetry sample.
    pub fn hil_sample(ts_ns: i64, index: u64) -> BoardSample {
        let t = index as f64;
        BoardSample {
            ts_ns,
            temp_c: HIL_BOARD_TEMP_BASE_C
                + HIL_BOARD_TEMP_SLOPE * t
                + HIL_BOARD_TEMP_WAVE_AMPLITUDE * (t * HIL_BOARD_TEMP_WAVE_FREQUENCY).sin(),
            cpu_util: HIL_BOARD_CPU_UTIL_BASE
                + HIL_BOARD_CPU_UTIL_AMPLITUDE * (t * HIL_BOARD_CPU_UTIL_FREQUENCY).sin(),
            per_core: HIL_BOARD_PER_CORE,
            cpu_freq_mhz: HIL_BOARD_CPU_FREQ_BASE_MHZ
                + ((index % HIL_BOARD_CPU_FREQ_MOD) as f64) * HIL_BOARD_CPU_FREQ_STEP_MHZ,
            throttled: HIL_BOARD_THROTTLED.into(),
            iowait: HIL_BOARD_IOWAIT,
            dirty_kb: index % HIL_BOARD_DIRTY_MOD,
            writeback_kb: index % HIL_BOARD_WRITEBACK_MOD,
        }
    }

    /// Sample thermal, CPU, and memory telemetry now.
    pub fn sample(&mut self) -> BoardSample {
        let mut out = BoardSample::default();
        if let Some(milli) = read_first_line("/sys/class/thermal/thermal_zone0/temp")
            .and_then(|text| text.parse::<f64>().ok())
        {
            out.temp_c = milli / 1000.0;
        }
        if let Some(khz) = read_first_line(
            "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq",
        )
        .and_then(|text| text.parse::<f64>().ok())
        {
            out.cpu_freq_mhz = khz / 1000.0;
        }
        if let Some((cores, aggregate)) = read_proc_stat() {
            if self.have_previous {
                let delta_total = aggregate.total.saturating_sub(self.previous_total[0]);
                let delta_idle = aggregate.idle_all.saturating_sub(self.previous_idle[0]);
                out.cpu_util = usage_percent(delta_total, delta_idle);
            }
            out.iowait = if aggregate.total > 0 {
                100.0 * aggregate.iowait as f64 / aggregate.total as f64
            } else {
                0.0
            };
            for core in 0..4 {
                if self.have_previous {
                    let delta_total = cores[core].total.saturating_sub(self.previous_total[core + 1]);
                    let delta_idle = cores[core].idle_all.saturating_sub(self.previous_idle[core]);
                    out.per_core[core] = usage_percent(delta_total, delta_idle);
                }
                self.previous_total[core + 1] = cores[core].total;
                self.previous_idle[core] = cores[core].idle_all;
            }
            self.previous_total[0] = aggregate.total;
            self.previous_idle[0] = aggregate.idle_all;
            self.have_previous = true;
        }
        if let Ok(meminfo) = fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("Dirty:") {
                    out.dirty_kb = rest
                        .split_whitespace()
                        .next()
                        .and_then(|value| value.parse::<u64>().ok())
                        .unwrap_or(0);
                } else if let Some(rest) = line.strip_prefix("Writeback:") {
                    out.writeback_kb = rest
                        .split_whitespace()
                        .next()
                        .and_then(|value| value.parse::<u64>().ok())
                        .unwrap_or(0);
                }
            }
        }
        let throttle = read_first_line(
            "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq",
        );
        let _ = throttle;
        out.throttled = read_first_line(
            "/sys/devices/platform/soc/soc:firmware/get_throttled",
        )
        .unwrap_or_else(|| "0x0".into());
        out
    }
}

impl Default for BoardHandler {
    fn default() -> Self {
        Self::new()
    }
}

fn read_first_line(path: &str) -> Option<String> {
    fs::read_to_string(path)
        .ok()
        .and_then(|text| text.lines().next().map(|line| line.trim().to_string()))
}

fn read_proc_stat() -> Option<([ProcStatSample; 4], ProcStatSample)> {
    let text = fs::read_to_string("/proc/stat").ok()?;
    let mut cores = [ProcStatSample::default(); 4];
    let mut aggregate = ProcStatSample::default();
    let mut have_aggregate = false;
    for line in text.lines() {
        if !line.starts_with("cpu") {
            continue;
        }
        let mut fields = line.split_whitespace();
        let Some(label) = fields.next() else {
            continue;
        };
        let user = fields.next().and_then(|value| value.parse::<u64>().ok()).unwrap_or(0);
        let nice = fields.next().and_then(|value| value.parse::<u64>().ok()).unwrap_or(0);
        let system = fields.next().and_then(|value| value.parse::<u64>().ok()).unwrap_or(0);
        let idle = fields.next().and_then(|value| value.parse::<u64>().ok()).unwrap_or(0);
        let iowait = fields.next().and_then(|value| value.parse::<u64>().ok()).unwrap_or(0);
        let sample = ProcStatSample {
            total: user + nice + system + idle + iowait,
            iowait,
            idle_all: idle + iowait,
        };
        if label == "cpu" {
            aggregate = sample;
            have_aggregate = true;
        } else if let Some(rest) = label.strip_prefix("cpu") {
            if let Ok(core) = rest.parse::<usize>() {
                if core < 4 {
                    cores[core] = sample;
                }
            }
        }
    }
    if have_aggregate {
        Some((cores, aggregate))
    } else {
        None
    }
}

fn usage_percent(total_delta: u64, idle_delta: u64) -> f64 {
    if total_delta == 0 {
        return 0.0;
    }
    let busy = total_delta.saturating_sub(idle_delta);
    100.0 * busy as f64 / total_delta as f64
}
