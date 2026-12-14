//! Detection cost per localizer: uncached detection of an entry's first
//! camera, image by image.

use std::time::Duration;

use anyhow::Result;
use serde::Serialize;
use vision_calibration_core::RunControl;
use vision_calibration_pipeline::dataset_runner::{Detection, build_planar_input};

use super::variant::Variant;
use crate::detect::{TimingCache, camera_spec};
use crate::manifest::dataset_spec;
use crate::registry::BenchEntry;

/// One localizer's detection time on one entry.
#[derive(Debug, Clone, Serialize)]
pub struct VariantTiming {
    /// The entry id.
    pub id: String,
    /// The localizer.
    pub variant: String,
    /// Images timed per round.
    pub images: usize,
    /// The lowest per-round median time per image, ms.
    pub median_ms: f64,
}

/// Time `images` images of `entry`'s first camera for each localizer, in
/// `rounds` interleaved rounds (each localizer once per round, so a change
/// in machine load reaches all of them); the lowest round median counts.
pub fn time_entry(
    entry: &BenchEntry,
    variants: &[Variant],
    images: usize,
    rounds: usize,
) -> Result<Vec<VariantTiming>> {
    let spec = camera_spec(&dataset_spec(entry)?, 0);
    let mut best = vec![f64::INFINITY; variants.len()];
    let mut counts = vec![0; variants.len()];
    for _ in 0..rounds.max(1) {
        for (k, variant) in variants.iter().enumerate() {
            let mut s = spec.clone();
            variant.apply(&mut s)?;
            let cache = TimingCache::new(Some(images));
            // A view without a board is not an error here; only the time counts.
            let _ = build_planar_input(
                &s,
                &entry.data_root,
                Detection::Cached(&cache),
                &RunControl::default(),
            );
            let mut d: Vec<Duration> = cache.durations();
            if d.is_empty() {
                continue;
            }
            d.sort();
            counts[k] = d.len();
            best[k] = best[k].min(d[d.len() / 2].as_secs_f64() * 1e3);
        }
    }
    Ok(variants
        .iter()
        .zip(best.iter().zip(counts))
        .map(|(v, (&ms, n))| VariantTiming {
            id: entry.id.clone(),
            variant: v.to_string(),
            images: n,
            median_ms: ms,
        })
        .collect())
}
