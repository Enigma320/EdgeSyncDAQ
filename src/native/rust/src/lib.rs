//! EdgeSyncDAQ Rust 2021 native backend library.
//!
//! Modules implement CPU scheduling, lock-free queues, slab allocation,
//! sidecar-locked state IPC, hardware protocols, encoding, and persistence.

#![deny(warnings)]

pub mod basler;
pub mod board;
pub mod config;
pub mod cpu_affinity;
pub mod encoder;
pub mod error;
pub mod frame;
pub mod gps;
pub mod json;
pub mod lwir;
pub mod metrics;
pub mod slab_pool;
pub mod spi0;
pub mod spsc;
pub mod state_ipc;
pub mod writer;

#[cfg(test)]
mod tests;
