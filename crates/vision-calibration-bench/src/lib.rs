//! Benchmarking harness for `calibration-rs`: the dataset registry and
//! acceptance gates, the public regression suite, metric records, and
//! solver, convergence-basin and corner-localizer studies.

pub mod baseline;
pub mod basin;
pub mod ceres;
pub mod dense;
#[cfg(feature = "tier-b")]
pub mod detect;
pub mod floor;
#[cfg(feature = "tier-b")]
pub mod localizer;
pub mod manifest;
pub mod record;
pub mod registry;
pub mod ringgrid_bias;
pub mod run;
pub mod solver;
mod stats;
pub mod suite;
