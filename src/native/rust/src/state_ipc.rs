//! Sidecar-locked JSON state IPC compatible with Python StateManager.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::error::{DaqError, Result};
use crate::json::Value;

const LOCK_EX: i32 = 2;
const LOCK_UN: i32 = 8;
const EINTR: i32 = 4;
const HISTORY_LIMIT: usize = 50;
const PROCESSED_LIMIT: usize = 200;

extern "C" {
    fn flock(fd: i32, operation: i32) -> i32;
}

struct SidecarLock {
    file: File,
}

impl SidecarLock {
    fn acquire(path: &Path) -> Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let lock_path = PathBuf::from(format!("{}.lock", path.display()));
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)?;
        loop {
            // SAFETY: `file` owns a valid file descriptor for this call.
            let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX) };
            if rc == 0 {
                break;
            }
            let error = std::io::Error::last_os_error();
            if error.raw_os_error() == Some(EINTR) {
                continue;
            }
            return Err(DaqError::Ipc(format!("flock failed: {error}")));
        }
        Ok(Self { file })
    }
}

impl Drop for SidecarLock {
    fn drop(&mut self) {
        // SAFETY: the descriptor is valid until `file` drops after this call.
        unsafe {
            flock(self.file.as_raw_fd(), LOCK_UN);
        }
    }
}

fn write_json_unlocked(path: &Path, value: &Value, fsync_file: bool) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let text = value.stringify_pretty();
    let temp = PathBuf::from(format!("{}.tmp.{}", path.display(), std::process::id()));
    let result = (|| -> Result<()> {
        let mut output = File::create(&temp)?;
        output.write_all(text.as_bytes())?;
        if fsync_file {
            output.sync_all()?;
        }
        output.flush()?;
        drop(output);
        fs::rename(&temp, path)?;
        if fsync_file {
            if let Some(parent) = path.parent() {
                if let Ok(directory) = File::open(parent) {
                    let _ = directory.sync_all();
                }
            }
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

fn read_json_unlocked(path: &Path) -> Option<Value> {
    let mut text = String::new();
    let mut input = File::open(path).ok()?;
    input.read_to_string(&mut text).ok()?;
    if text.trim().is_empty() {
        return None;
    }
    Value::parse(&text).ok()
}

/// File-based state, PID, history, and command IPC store.
#[derive(Clone, Debug)]
pub struct StateIpc {
    state_dir: PathBuf,
    state_file: PathBuf,
    pid_file: PathBuf,
    history_file: PathBuf,
    config_file: PathBuf,
    commands_dir: PathBuf,
}

impl StateIpc {
    /// Create a store rooted at `state_dir`.
    pub fn new(state_dir: PathBuf) -> Self {
        Self {
            state_file: state_dir.join("collector_state.json"),
            pid_file: state_dir.join("collector_pid.txt"),
            history_file: state_dir.join("run_history.json"),
            config_file: state_dir.join("collector_settings.json"),
            commands_dir: state_dir.join("commands"),
            state_dir,
        }
    }

    /// Create state and command folders plus placeholder files.
    pub fn ensure_directories(&self) -> Result<()> {
        fs::create_dir_all(&self.state_dir)?;
        fs::create_dir_all(&self.commands_dir)?;
        fs::create_dir_all(self.commands_dir.join("processed"))?;
        for path in [
            &self.state_file,
            &self.pid_file,
            &self.config_file,
            &self.history_file,
        ] {
            if !path.exists() {
                OpenOptions::new()
                    .create(true)
                    .truncate(false)
                    .read(true)
                    .write(true)
                    .open(path)?;
            }
        }
        Ok(())
    }

    /// Atomically write JSON under the sidecar lock.
    pub fn write_json_atomic(&self, path: &Path, value: &Value, fsync_file: bool) -> Result<()> {
        let _lock = SidecarLock::acquire(path)?;
        write_json_unlocked(path, value, fsync_file)
    }

    /// Read JSON under the sidecar lock.
    pub fn read_json(&self, path: &Path) -> Result<Option<Value>> {
        if !path.exists() {
            return Ok(None);
        }
        let _lock = SidecarLock::acquire(path)?;
        Ok(read_json_unlocked(path))
    }

    /// Save daemon state with a fresh `last_update` timestamp.
    pub fn save_state(&self, state: &Value) -> Result<()> {
        let mut copy = match state.as_object() {
            Some(map) => map.clone(),
            None => BTreeMap::new(),
        };
        copy.insert("last_update".into(), Value::Float(epoch_seconds()));
        self.write_json_atomic(&self.state_file, &Value::Object(copy), false)
    }

    /// Load daemon state, returning defaults when absent or corrupt.
    pub fn load_state(&self) -> Value {
        match self.read_json(&self.state_file) {
            Ok(Some(value)) if value.is_object() => value,
            _ => default_state(),
        }
    }

    /// Save the current process ID as JSON.
    pub fn save_pid(&self, pid: i64) -> Result<()> {
        let mut map = BTreeMap::new();
        map.insert("pid".into(), Value::Int(pid));
        self.write_json_atomic(&self.pid_file, &Value::Object(map), true)
    }

    /// Load the saved process ID.
    pub fn load_pid(&self) -> Option<i64> {
        match self.read_json(&self.pid_file) {
            Ok(Some(value)) => value.get("pid").and_then(Value::as_i64),
            _ => None,
        }
    }

    /// Remove the PID file when it exists.
    pub fn clear_pid(&self) {
        if let Err(error) = fs::remove_file(&self.pid_file) {
            if error.kind() != std::io::ErrorKind::NotFound {
                eprintln!("edgesyncdaq-rs: cannot remove PID file: {error}");
            }
        }
    }

    /// Append one run history entry, keeping the newest 50.
    pub fn append_history(&self, entry: Value) -> Result<()> {
        let _lock = SidecarLock::acquire(&self.history_file)?;
        let mut history = match read_json_unlocked(&self.history_file) {
            Some(Value::Array(items)) => items,
            _ => Vec::new(),
        };
        history.push(entry);
        if history.len() > HISTORY_LIMIT {
            let excess = history.len() - HISTORY_LIMIT;
            history.drain(0..excess);
        }
        write_json_unlocked(&self.history_file, &Value::Array(history), true)
    }

    /// Return the saved run history array.
    pub fn load_history(&self) -> Value {
        match self.read_json(&self.history_file) {
            Ok(Some(Value::Array(items))) => Value::Array(items),
            _ => Value::Array(Vec::new()),
        }
    }

    /// Read pending commands in timestamp order and archive them.
    pub fn poll_commands(&self) -> Vec<Value> {
        let mut entries: Vec<(String, PathBuf)> = Vec::new();
        if let Ok(directory) = fs::read_dir(&self.commands_dir) {
            for item in directory.flatten() {
                let path = item.path();
                if !path.is_file() {
                    continue;
                }
                let Some(name) = path.file_name().and_then(|value| value.to_str()) else {
                    continue;
                };
                if name.starts_with("cmd_") && name.ends_with(".json") {
                    entries.push((command_sort_key(name, &path), path));
                }
            }
        }
        entries.sort_by(|left, right| left.0.cmp(&right.0));
        let processed = self.commands_dir.join("processed");
        let _ = fs::create_dir_all(&processed);
        let mut commands = Vec::new();
        for (_, path) in entries {
            if let Ok(_lock) = SidecarLock::acquire(&path) {
                if let Some(value) = read_json_unlocked(&path) {
                    commands.push(value);
                }
            }
            if let Some(name) = path.file_name() {
                let archived = processed.join(name);
                let _ = fs::remove_file(&archived);
                if fs::rename(&path, &archived).is_err() {
                    let _ = fs::remove_file(&path);
                }
            }
        }
        self.trim_processed(&processed);
        commands
    }

    fn trim_processed(&self, processed: &Path) {
        let mut archived: Vec<(SystemTime, PathBuf)> = Vec::new();
        if let Ok(directory) = fs::read_dir(processed) {
            for item in directory.flatten() {
                let path = item.path();
                let Some(name) = path.file_name().and_then(|value| value.to_str()) else {
                    continue;
                };
                if name.starts_with("cmd_") {
                    let stamp = item
                        .metadata()
                        .and_then(|meta| meta.modified())
                        .unwrap_or(UNIX_EPOCH);
                    archived.push((stamp, path));
                }
            }
        }
        archived.sort_by_key(|left| left.0);
        if archived.len() > PROCESSED_LIMIT {
            for (_, path) in archived.iter().take(archived.len() - PROCESSED_LIMIT) {
                let _ = fs::remove_file(path);
            }
        }
    }

    /// Return the state JSON path.
    pub fn state_file(&self) -> &Path {
        &self.state_file
    }

    /// Return the commands directory.
    pub fn commands_dir(&self) -> &Path {
        &self.commands_dir
    }
}

fn command_sort_key(name: &str, path: &Path) -> String {
    let mut parts = name.split('_');
    if parts.next() == Some("cmd") {
        if let Some(stamp) = parts.next().and_then(|value| value.parse::<i64>().ok()) {
            return format!("{stamp:020}_{name}");
        }
    }
    let modified = fs::metadata(path)
        .and_then(|meta| meta.modified())
        .ok()
        .and_then(|stamp| stamp.duration_since(UNIX_EPOCH).ok())
        .map(|duration| duration.as_nanos() as i64)
        .unwrap_or(0);
    format!("{modified:020}_{name}")
}

fn epoch_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs_f64())
        .unwrap_or(0.0)
}

fn default_state() -> Value {
    let mut map = BTreeMap::new();
    map.insert("status".into(), Value::Str("idle".into()));
    map.insert("start_time".into(), Value::Null);
    map.insert("elapsed_time".into(), Value::Float(0.0));
    map.insert("duration".into(), Value::Float(0.0));
    map.insert("progress".into(), Value::Float(0.0));
    map.insert("frame_m_count".into(), Value::Int(0));
    map.insert("frame_t_count".into(), Value::Int(0));
    map.insert("frames_dropped".into(), Value::Int(0));
    map.insert("frames_queue_dropped".into(), Value::Int(0));
    map.insert("data_dir".into(), Value::Null);
    map.insert("sensors_dropped".into(), Value::Int(0));
    map.insert("imu_count".into(), Value::Int(0));
    map.insert("mag_count".into(), Value::Int(0));
    map.insert("bmp_count".into(), Value::Int(0));
    map.insert("gps_count".into(), Value::Int(0));
    map.insert("board_count".into(), Value::Int(0));
    map.insert("write_count".into(), Value::Int(0));
    map.insert("errors".into(), Value::Array(Vec::new()));
    Value::Object(map)
}
