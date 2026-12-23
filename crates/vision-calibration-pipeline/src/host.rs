//! What a workflow asks of the machine it runs on besides the filesystem:
//! the clock and a process id. The standard library panics on both on
//! `wasm32-unknown-unknown`, where the clock is the JavaScript host's and
//! there is no process.

#[cfg(all(target_family = "wasm", target_os = "unknown"))]
pub(crate) use web_time::Instant;
#[cfg(all(target_family = "wasm", target_os = "unknown"))]
use web_time::SystemTime;

#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
pub(crate) use std::time::Instant;
#[cfg(not(all(target_family = "wasm", target_os = "unknown")))]
use std::time::SystemTime;

/// Seconds since the Unix epoch.
///
/// A clock set before 1970 yields `0` rather than panicking: this stamps
/// session metadata, export records and runs, and a nonsense timestamp is a
/// far better outcome there than aborting a calibration that has already
/// run.
pub(crate) fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

/// The process id; `0` where there is no process.
pub(crate) fn process_id() -> u32 {
    if cfg!(all(target_family = "wasm", target_os = "unknown")) {
        0
    } else {
        std::process::id()
    }
}
