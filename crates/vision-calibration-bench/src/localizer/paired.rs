//! Paired comparisons of a localizer with the reference over the same
//! held-out views, with intervals that resample folds, not views.
//!
//! The views of one fold share that fold's calibration (and, for a robot
//! dataset, its hand-eye): their errors are correlated, and an interval
//! that resamples views as if they were independent is too narrow. The
//! bootstrap here draws whole folds with replacement; with the study's
//! five folds it is coarse, and the per-fold ratios are reported beside it.

use serde::{Deserialize, Serialize};

use super::eval::{VariantEval, ViewScore};
use super::stats::{quantile, uniform};

/// Bootstrap draws.
pub const DRAWS: usize = 2000;

/// One residual compared over the views both localizers have.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedRatio {
    /// Pooled RMS (`sqrt(Σ ssr / Σ n)` over the views) of the localizer
    /// over the reference's.
    pub ratio: f64,
    /// 95 % interval of the ratio, folds resampled.
    pub ci: [f64; 2],
    /// The ratio within each fold.
    pub fold_ratios: Vec<f64>,
    /// Folds where the localizer is lower.
    pub folds_lower: usize,
    /// Views where the localizer is lower.
    pub views_lower: usize,
    /// Views compared.
    pub views: usize,
}

/// A localizer against the study's reference.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Paired {
    /// The localizer.
    pub variant: String,
    /// `common` (the corners every localizer found) or `own`.
    pub corners: String,
    /// The held-out residual after each camera's pose is refitted.
    pub refit: Option<PairedRatio>,
    /// The robot-predicted residual.
    pub robot: Option<PairedRatio>,
}

/// One view's residual: `(fold, ssr, n)` of reference and localizer.
type Pair = (usize, [f64; 2], [usize; 2]);

fn pooled(pairs: &[&Pair]) -> f64 {
    let (mut s, mut n) = ([0.0; 2], [0usize; 2]);
    for (_, ssr, cnt) in pairs {
        for k in 0..2 {
            s[k] += ssr[k];
            n[k] += cnt[k];
        }
    }
    (s[1] / n[1] as f64).sqrt() / (s[0] / n[0] as f64).sqrt()
}

/// Compare one residual (`pick` gives a view's `(ssr, n)`).
fn compare(
    reference: &[ViewScore],
    other: &[ViewScore],
    pick: impl Fn(&ViewScore) -> (f64, usize),
    seed: u64,
) -> Option<PairedRatio> {
    let pairs: Vec<Pair> = reference
        .iter()
        .filter_map(|a| {
            let b = other.iter().find(|b| b.key == a.key)?;
            let ((sa, na), (sb, nb)) = (pick(a), pick(b));
            (na > 0 && nb > 0).then_some((a.fold, [sa, sb], [na, nb]))
        })
        .collect();
    if pairs.is_empty() {
        return None;
    }
    let mut folds: Vec<usize> = pairs.iter().map(|p| p.0).collect();
    folds.sort_unstable();
    folds.dedup();
    let by_fold: Vec<Vec<&Pair>> = folds
        .iter()
        .map(|f| pairs.iter().filter(|p| p.0 == *f).collect())
        .collect();
    let mut state = seed;
    let mut draws: Vec<f64> = (0..DRAWS)
        .map(|_| {
            let drawn: Vec<&Pair> = (0..by_fold.len())
                .flat_map(|_| {
                    let k = ((uniform(&mut state) * by_fold.len() as f64) as usize)
                        .min(by_fold.len() - 1);
                    by_fold[k].iter().copied()
                })
                .collect();
            pooled(&drawn)
        })
        .collect();
    draws.sort_by(f64::total_cmp);
    let fold_ratios: Vec<f64> = by_fold.iter().map(|f| pooled(f)).collect();
    let all: Vec<&Pair> = pairs.iter().collect();
    Some(PairedRatio {
        ratio: pooled(&all),
        ci: [quantile(&draws, 0.025), quantile(&draws, 0.975)],
        folds_lower: fold_ratios.iter().filter(|r| **r < 1.0).count(),
        fold_ratios,
        views_lower: pairs
            .iter()
            .filter(|(_, s, n)| s[1] / (n[1] as f64) < s[0] / (n[0] as f64))
            .count(),
        views: pairs.len(),
    })
}

/// `other` against `reference`, both on the same `corners`.
pub fn paired(reference: &VariantEval, other: &VariantEval, corners: &str, seed: u64) -> Paired {
    Paired {
        variant: other.variant.clone(),
        corners: corners.to_owned(),
        refit: compare(
            &reference.per_view,
            &other.per_view,
            |v| (v.refit_ssr, v.refit_n),
            seed,
        ),
        robot: compare(
            &reference.per_view,
            &other.per_view,
            |v| (v.robot_ssr, v.robot_n),
            seed,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(key: usize, fold: usize, rms: f64) -> ViewScore {
        ViewScore {
            key,
            fold,
            refit_ssr: rms * rms * 10.0,
            refit_n: 10,
            robot_ssr: 0.0,
            robot_n: 0,
        }
    }

    #[test]
    fn a_fold_shared_offset_widens_the_interval() {
        // Ten views in each of five folds; the localizer is 10 % lower on
        // average, but by fold: 0.7, 0.9, 1.0, 1.0, 0.9.
        let factors = [0.7, 0.9, 1.0, 1.0, 0.9];
        let reference: Vec<ViewScore> = (0..50).map(|k| view(k, k % 5, 1.0)).collect();
        let other: Vec<ViewScore> = (0..50).map(|k| view(k, k % 5, factors[k % 5])).collect();
        let r = compare(&reference, &other, |v| (v.refit_ssr, v.refit_n), 1).unwrap();
        assert_eq!(r.views, 50);
        assert_eq!(r.folds_lower, 3);
        assert_eq!(r.views_lower, 30);
        let pooled = (factors.iter().map(|f| f * f).sum::<f64>() / 5.0).sqrt();
        assert!((r.ratio - pooled).abs() < 1e-12);
        for (got, f) in r.fold_ratios.iter().zip(factors) {
            assert!((got - f).abs() < 1e-12);
        }
        // The interval spans the folds' spread, not a view-level one (which
        // would be nearly a point: every view in a fold agrees).
        assert!(r.ci[0] < 0.85 && r.ci[1] > 0.95, "{:?}", r.ci);
        assert!(r.ci[0] >= 0.7 && r.ci[1] <= 1.0);
        // Seeded: the same seed gives the same interval.
        let again = compare(&reference, &other, |v| (v.refit_ssr, v.refit_n), 1).unwrap();
        assert_eq!(r.ci, again.ci);
    }

    #[test]
    fn views_missing_from_either_side_are_left_out() {
        let reference = vec![view(0, 0, 1.0), view(1, 1, 1.0)];
        let other = vec![view(1, 1, 0.5), view(2, 2, 0.5)];
        let r = compare(&reference, &other, |v| (v.refit_ssr, v.refit_n), 1).unwrap();
        assert_eq!(r.views, 1);
        assert!((r.ratio - 0.5).abs() < 1e-12);
        assert!(compare(&reference, &other, |v| (v.robot_ssr, v.robot_n), 1).is_none());
    }
}
