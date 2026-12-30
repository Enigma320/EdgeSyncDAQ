//! Linux CPU affinity, real-time scheduler fallback, and memory locking.

use std::collections::BTreeMap;
use std::io;
use std::sync::Mutex;

use crate::config::{CpuSchedulingConfig, HandlerAffinity, SchedulingPolicy};
use crate::error::{DaqError, Result};
use crate::json::Value;

const CPU_SETSIZE: usize = 1024;
const CPU_WORDS: usize = CPU_SETSIZE / 64;
const SCHED_OTHER: i32 = 0;
const SCHED_FIFO: i32 = 1;
const SCHED_RR: i32 = 2;
const RLIMIT_MEMLOCK: i32 = 8;
const RLIM_INFINITY: u64 = u64::MAX;
const MCL_CURRENT: i32 = 1;
const MCL_FUTURE: i32 = 2;
const MIN_MLOCK_BYTES: u64 = 256 * 1024 * 1024;

#[repr(C)]
struct CpuSet {
    bits: [u64; CPU_WORDS],
}

#[repr(C)]
struct SchedParam {
    sched_priority: i32,
}

#[repr(C)]
struct RLimit {
    rlim_cur: u64,
    rlim_max: u64,
}

extern "C" {
    fn pthread_self() -> usize;
    fn pthread_setaffinity_np(thread: usize, cpusetsize: usize, cpuset: *const CpuSet) -> i32;
    fn sched_setscheduler(pid: i32, policy: i32, param: *const SchedParam) -> i32;
    fn getrlimit(resource: i32, rlim: *mut RLimit) -> i32;
    fn mlockall(flags: i32) -> i32;
}

/// Runtime outcome of applying one handler's CPU scheduling.
#[derive(Clone, Copy, Debug, Default)]
pub struct ApplyOutcome {
    /// True when pthread_setaffinity_np succeeded.
    pub affinity_applied: bool,
    /// True when FIFO or RR was accepted.
    pub realtime_applied: bool,
    /// True when the scheduler policy fell back to OTHER.
    pub fallback_other: bool,
}

/// Apply affinity and scheduler policy to the calling thread.
///
/// Affinity is always applied.  An EPERM from ``sched_setscheduler`` is
/// reported as a warning and the thread continues under SCHED_OTHER.
pub fn apply_current_thread_scheduling_result(
    affinity: &HandlerAffinity,
) -> Result<ApplyOutcome> {
    if affinity.cores.is_empty() {
        return Err(DaqError::Cpu("empty affinity set".into()));
    }
    let mut set = CpuSet {
        bits: [0u64; CPU_WORDS],
    };
    for core in &affinity.cores {
        let index = *core as usize;
        if index >= CPU_SETSIZE {
            return Err(DaqError::Cpu(format!("core {index} out of range")));
        }
        set.bits[index / 64] |= 1u64 << (index % 64);
    }
    // SAFETY: pthread_self takes no pointers and returns the current thread ID.
    let thread = unsafe { pthread_self() };
    // SAFETY: `set` is a valid, initialized cpu_set_t for the duration of the call.
    let affinity_rc = unsafe {
        pthread_setaffinity_np(thread, std::mem::size_of::<CpuSet>(), &set)
    };
    let mut outcome = ApplyOutcome {
        affinity_applied: affinity_rc == 0,
        realtime_applied: false,
        fallback_other: false,
    };
    if affinity_rc != 0 {
        return Err(DaqError::Cpu(format!(
            "pthread_setaffinity_np failed: {}",
            io::Error::from_raw_os_error(affinity_rc)
        )));
    }
    let policy = match affinity.policy {
        SchedulingPolicy::Other => SCHED_OTHER,
        SchedulingPolicy::Fifo => SCHED_FIFO,
        SchedulingPolicy::Rr => SCHED_RR,
    };
    let param = SchedParam {
        sched_priority: affinity.priority,
    };
    // SAFETY: pid 0 selects the calling thread and `param` is valid for the call.
    let sched_rc = unsafe { sched_setscheduler(0, policy, &param) };
    if sched_rc != 0 {
        let saved = io::Error::last_os_error();
        outcome.fallback_other = true;
        if saved.raw_os_error() != Some(1) {
            eprintln!("edgesyncdaq-rs: sched_setscheduler fallback to OTHER: {saved}");
        }
    } else {
        outcome.realtime_applied = affinity.policy != SchedulingPolicy::Other;
    }
    Ok(outcome)
}

/// Apply affinity and scheduler policy to the calling thread.
///
/// Affinity is always applied.  An EPERM from ``sched_setscheduler`` is
/// reported as a warning and the thread continues under SCHED_OTHER.
pub fn apply_current_thread_scheduling(affinity: &HandlerAffinity) -> Result<()> {
    apply_current_thread_scheduling_result(affinity).map(|_| ())
}

/// Thread-safe record of applied handler mappings.
#[derive(Default)]
pub struct SchedulingReport {
    applied: Mutex<BTreeMap<String, Value>>,
}

impl SchedulingReport {
    /// Create an empty applied-mapping report.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record the runtime outcome for one handler.
    pub fn record(&self, handler: &str, affinity: &HandlerAffinity, outcome: ApplyOutcome) {
        let mut entry = BTreeMap::new();
        entry.insert(
            "cores".into(),
            Value::Array(
                affinity
                    .cores
                    .iter()
                    .map(|core| Value::Int(i64::from(*core)))
                    .collect(),
            ),
        );
        entry.insert("policy".into(), Value::Str(affinity.policy.as_str().into()));
        entry.insert("priority".into(), Value::Int(i64::from(affinity.priority)));
        entry.insert(
            "effective_policy".into(),
            Value::Str(
                if outcome.fallback_other {
                    "OTHER"
                } else {
                    affinity.policy.as_str()
                }
                .into(),
            ),
        );
        entry.insert(
            "affinity_applied".into(),
            Value::Bool(outcome.affinity_applied),
        );
        entry.insert(
            "realtime_applied".into(),
            Value::Bool(outcome.realtime_applied),
        );
        entry.insert("fallback".into(), Value::Bool(outcome.fallback_other));
        entry.insert(
            "threads".into(),
            Value::Array(vec![Value::Str(handler.into())]),
        );
        let mut guard = match self.applied.lock() {
            Ok(value) => value,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.insert(handler.into(), Value::Object(entry));
    }

    /// Return the full scheduling config with the ``applied`` map added.
    pub fn with_applied(&self, config: &CpuSchedulingConfig) -> Value {
        let mut value = config.to_json();
        let applied = {
            let guard = match self.applied.lock() {
                Ok(value) => value,
                Err(poisoned) => poisoned.into_inner(),
            };
            Value::Object(guard.clone())
        };
        if let Value::Object(map) = &mut value {
            map.insert("applied".into(), applied);
        }
        value
    }
}

/// Apply the configured affinity for a named handler and record it.
pub fn apply_handler(config: &CpuSchedulingConfig, report: &SchedulingReport, handler: &str) {
    if let Some(affinity) = config.find(handler) {
        match apply_current_thread_scheduling_result(affinity) {
            Ok(outcome) => report.record(handler, affinity, outcome),
            Err(error) => {
                eprintln!("edgesyncdaq-rs: {handler}: {error}");
                report.record(
                    handler,
                    affinity,
                    ApplyOutcome {
                        affinity_applied: false,
                        realtime_applied: false,
                        fallback_other: affinity.policy != SchedulingPolicy::Other,
                    },
                );
            }
        }
    }
}

/// Query RLIMIT_MEMLOCK and call mlockall after buffer allocation.
///
/// Returns ``Ok(false)`` with a message when locking is disabled or skipped.
/// Locking requires RLIM_INFINITY or at least 256 MiB and the working set so
/// that MCL_FUTURE does not make later thread stack allocations fail.
pub fn lock_process_memory(
    enabled: bool,
    working_set_bytes: usize,
) -> Result<(bool, String)> {
    if !enabled {
        return Ok((false, "mlock disabled by configuration".into()));
    }
    let mut limit = RLimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `limit` is a valid writable rlimit structure for this call.
    let rc = unsafe { getrlimit(RLIMIT_MEMLOCK, &mut limit) };
    if rc != 0 {
        return Err(DaqError::Cpu(format!(
            "getrlimit(RLIMIT_MEMLOCK) failed: {}",
            io::Error::last_os_error()
        )));
    }
    let required = (working_set_bytes as u64).max(MIN_MLOCK_BYTES);
    if limit.rlim_cur != RLIM_INFINITY && limit.rlim_cur < required {
        return Ok((
            false,
            "RLIMIT_MEMLOCK below 256 MiB or working set; skipping mlockall".into(),
        ));
    }
    // SAFETY: mlockall takes integer flags and no pointers.
    let rc = unsafe { mlockall(MCL_CURRENT | MCL_FUTURE) };
    if rc != 0 {
        return Ok((
            false,
            "mlockall failed; continuing without locked memory".into(),
        ));
    }
    Ok((true, "mlockall succeeded".into()))
}
