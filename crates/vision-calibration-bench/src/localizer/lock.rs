//! Pixel locking: whether a localizer's corner coordinates gather at a
//! fixed position within the pixel, a systematic error that needs no truth
//! to see.
//!
//! A board's corners fall at every sub-pixel position alike, so a
//! localizer without bias gives coordinates whose fractional parts are
//! uniform. A localizer that pulls corners toward pixel centres (or
//! between them) does not: the mean of `cos(2π·frac)` over every x and y
//! coordinate is 0 for uniform fractions, positive when they gather at
//! integers, negative when they gather at half-integers.

use serde::{Deserialize, Serialize};
use vision_calibration_core::Pt2;

/// The pixel-locking statistic of a set of corner coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PixelLock {
    /// Mean of `cos(2π·frac(c))` over every x and y coordinate `c`.
    pub mean_cos: f64,
    /// Its standard error, treating the coordinates as independent.
    pub se: f64,
    /// Coordinates (twice the corners).
    pub n: usize,
}

impl PixelLock {
    /// The statistic of `points`; `None` with fewer than two coordinates.
    pub fn of<'a>(points: impl IntoIterator<Item = &'a Pt2>) -> Option<Self> {
        let c: Vec<f64> = points
            .into_iter()
            .flat_map(|p| [p.x, p.y])
            .filter(|v| v.is_finite())
            .map(|v| (std::f64::consts::TAU * v.rem_euclid(1.0)).cos())
            .collect();
        let n = c.len();
        if n < 2 {
            return None;
        }
        let mean = c.iter().sum::<f64>() / n as f64;
        let var = c.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
        Some(Self {
            mean_cos: mean,
            se: (var / n as f64).sqrt(),
            n,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::localizer::stats::uniform;

    fn points(f: impl Fn(f64) -> f64) -> Vec<Pt2> {
        let mut state = 3u64;
        (0..5000)
            .map(|k| {
                let base = f64::from(k % 70) * 13.0;
                Pt2::new(base + f(uniform(&mut state)), base + f(uniform(&mut state)))
            })
            .collect()
    }

    #[test]
    fn uniform_fractions_are_unlocked() {
        let lock = PixelLock::of(&points(|u| u)).unwrap();
        assert_eq!(lock.n, 10_000);
        assert!(lock.mean_cos.abs() < 3.0 * lock.se, "{lock:?}");
        // cos of a uniform phase has variance 1/2.
        assert!((lock.se - (0.5f64 / 1e4).sqrt()).abs() < 1e-3);
    }

    #[test]
    fn a_pull_toward_the_pixel_grid_shows_and_its_side_with_it() {
        // Each coordinate pulled a fifth of the way toward the nearest
        // integer, as a centre of mass on a pixel grid does.
        let pull = |u: f64| u - 0.2 * (u - u.round());
        let to_integers = PixelLock::of(&points(pull)).unwrap();
        assert!(
            to_integers.mean_cos > 10.0 * to_integers.se,
            "{to_integers:?}"
        );
        let to_halves = PixelLock::of(&points(|u| pull(u) + 0.5)).unwrap();
        assert!(to_halves.mean_cos < -10.0 * to_halves.se, "{to_halves:?}");
        assert!((to_integers.mean_cos + to_halves.mean_cos).abs() < 1e-9);
        // Negative coordinates take the same fractional part convention.
        let neg: Vec<Pt2> = points(pull)
            .iter()
            .map(|p| Pt2::new(p.x - 1e3, p.y - 1e3))
            .collect();
        assert!((PixelLock::of(&neg).unwrap().mean_cos - to_integers.mean_cos).abs() < 1e-9);
    }
}
