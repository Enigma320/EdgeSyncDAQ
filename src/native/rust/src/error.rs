//! Typed error definitions for the Rust acquisition daemon.

use thiserror::Error;

/// Top-level daemon error type.
#[derive(Debug, Error)]
pub enum DaqError {
    /// Filesystem or OS I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON parsing or serialization failure.
    #[error("JSON error: {0}")]
    Json(String),
    /// Invalid configuration or preset.
    #[error("config error: {0}")]
    Config(String),
    /// CPU affinity or scheduler failure.
    #[error("CPU scheduling error: {0}")]
    Cpu(String),
    /// State IPC failure.
    #[error("state IPC error: {0}")]
    Ipc(String),
    /// SPI0 sensor protocol failure.
    #[error("sensor error: {0}")]
    Sensor(String),
    /// GNSS protocol failure.
    #[error("GNSS error: {0}")]
    Gps(String),
    /// Camera capture failure.
    #[error("camera error: {0}")]
    Camera(String),
    /// Frame encoding failure.
    #[error("encoder error: {0}")]
    Encoder(String),
    /// Session writer failure.
    #[error("writer error: {0}")]
    Writer(String),
}

/// Convenience result alias.
pub type Result<T> = std::result::Result<T, DaqError>;
