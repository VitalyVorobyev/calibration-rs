//! The study's small statistics: residual accumulators and bins, means
//! with standard errors clustered by view, the seeded generator behind its
//! resampling.

use serde::{Deserialize, Serialize};

/// The SplitMix64 step: a seeded, platform-independent stream for the
/// study's split halves, bootstrap draws and rendered offsets.
pub fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Advance `state` and return a uniform draw in `[0, 1)`.
pub fn uniform(state: &mut u64) -> f64 {
    // The classic SplitMix64 stream: `splitmix64` adds the increment that
    // advances the state.
    let x = splitmix64(*state);
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    (x >> 11) as f64 / (1u64 << 53) as f64
}

/// Root mean square of `v`, `None` when empty.
pub fn rms(v: &[f64]) -> Option<f64> {
    (!v.is_empty()).then(|| (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt())
}

/// Residual lengths (px) and their summaries.
#[derive(Debug, Clone, Default)]
pub struct Acc {
    /// Each residual's length, px.
    pub errs: Vec<f64>,
    radial_sum: f64,
}

impl Acc {
    /// Add one residual `[dx, dy]`.
    pub fn push(&mut self, e: [f64; 2]) {
        self.errs.push(e[0].hypot(e[1]));
    }
    /// The RMS length.
    pub fn rms(&self) -> Option<f64> {
        rms(&self.errs)
    }
    /// The median length.
    pub fn median(&self) -> Option<f64> {
        if self.errs.is_empty() {
            return None;
        }
        let mut v = self.errs.clone();
        v.sort_by(f64::total_cmp);
        Some(v[v.len() / 2])
    }
    /// The sum of squared lengths.
    pub fn ssr(&self) -> f64 {
        self.errs.iter().map(|e| e * e).sum()
    }
}

/// One bin of the held-out residual.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Bin {
    /// The bin's range.
    pub label: String,
    /// Corners in it.
    pub n: usize,
    /// Their RMS residual, px.
    pub rms_px: Option<f64>,
    /// Their mean residual along the radius from the principal point
    /// (positive outward), px; radial bins only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_radial_px: Option<f64>,
}

/// Residuals binned by a scalar (radius, obliquity, scale, blur).
pub struct Bins {
    edges: &'static [f64],
    unit: &'static str,
    accs: Vec<Acc>,
}

impl Bins {
    /// Bins with these lower edges.
    pub fn new(edges: &'static [f64], unit: &'static str) -> Self {
        Self {
            edges,
            unit,
            accs: vec![Acc::default(); edges.len()],
        }
    }
    /// Add residual `e` at `x`, with its signed radial component.
    pub fn push(&mut self, x: f64, e: [f64; 2], radial: f64) {
        if !x.is_finite() {
            return;
        }
        let i = self.edges.iter().rposition(|&lo| x >= lo).unwrap_or(0);
        self.accs[i].push(e);
        self.accs[i].radial_sum += radial;
    }
    /// The bins' summaries.
    pub fn finish(&self, with_radial: bool) -> Vec<Bin> {
        self.accs
            .iter()
            .enumerate()
            .map(|(i, acc)| Bin {
                label: match self.edges.get(i + 1) {
                    Some(hi) => format!("{}–{} {}", self.edges[i], hi, self.unit),
                    None => format!("≥{} {}", self.edges[i], self.unit),
                },
                n: acc.errs.len(),
                rms_px: acc.rms(),
                mean_radial_px: (with_radial && !acc.errs.is_empty())
                    .then_some(acc.radial_sum / acc.errs.len() as f64),
            })
            .collect()
    }
}

/// A signed mean with its standard error, clustered by view: the errors of
/// one view's corners share that view's pose and are not independent.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClusteredMean {
    /// The mean over every sample.
    pub mean: f64,
    /// Its standard error, from the scatter of the views' sums about the
    /// mean (the cluster-robust "sandwich" estimate with the `G/(G−1)`
    /// small-sample factor).
    pub se: f64,
    /// Samples.
    pub n: usize,
    /// Views (clusters) with at least one sample.
    pub views: usize,
}

/// Samples grouped by view.
#[derive(Debug, Clone, Default)]
pub struct Clustered {
    groups: Vec<Vec<f64>>,
}

impl Clustered {
    /// Start a new view's group.
    pub fn next_view(&mut self) {
        if self.groups.last().is_none_or(|g| !g.is_empty()) {
            self.groups.push(Vec::new());
        }
    }
    /// The current view's group (a first one is opened when needed).
    pub fn current(&mut self) -> &mut Vec<f64> {
        if self.groups.is_empty() {
            self.groups.push(Vec::new());
        }
        self.groups.last_mut().expect("a group was just pushed")
    }
    /// Every sample.
    pub fn all(&self) -> Vec<f64> {
        self.groups.iter().flatten().copied().collect()
    }
    /// Samples.
    pub fn len(&self) -> usize {
        self.groups.iter().map(Vec::len).sum()
    }
    /// Whether there is no sample.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The RMS over every sample.
    pub fn rms(&self) -> Option<f64> {
        rms(&self.all())
    }
    /// The signed mean and its view-clustered standard error; `None` with
    /// fewer than two views.
    pub fn mean(&self) -> Option<ClusteredMean> {
        let groups: Vec<&Vec<f64>> = self.groups.iter().filter(|g| !g.is_empty()).collect();
        let n = self.len();
        if groups.len() < 2 {
            return None;
        }
        let mean = groups.iter().flat_map(|g| g.iter()).sum::<f64>() / n as f64;
        let g = groups.len() as f64;
        let meat: f64 = groups
            .iter()
            .map(|grp| grp.iter().map(|x| x - mean).sum::<f64>().powi(2))
            .sum();
        let se = (meat * g / (g - 1.0)).sqrt() / n as f64;
        Some(ClusteredMean {
            mean,
            se,
            n,
            views: groups.len(),
        })
    }
}

/// The `q`-quantile (`0..=1`) of sorted `v` by the nearest rank.
pub fn quantile(v: &[f64], q: f64) -> f64 {
    let i = ((v.len() as f64 - 1.0) * q).round() as usize;
    v[i.min(v.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_is_in_range_and_seeded() {
        let (mut a, mut b) = (7u64, 7u64);
        for _ in 0..1000 {
            let x = uniform(&mut a);
            assert!((0.0..1.0).contains(&x));
            assert_eq!(x, uniform(&mut b));
        }
    }

    #[test]
    fn clustered_mean_counts_views_not_corners() {
        // Two views with opposite offsets: the mean is 0, and the standard
        // error reflects two clusters, however many corners each has.
        let mut c = Clustered::default();
        c.current().extend([1.0; 100]);
        c.next_view();
        c.current().extend([-1.0; 100]);
        let m = c.mean().unwrap();
        assert_eq!((m.n, m.views), (200, 2));
        assert!(m.mean.abs() < 1e-12);
        // Each view sums to ±100 about the mean: sqrt(2·100²·2)/200 = 1.
        assert!((m.se - 1.0).abs() < 1e-12, "{}", m.se);
        // Independent samples would claim sd/sqrt(n) = 0.07.
        c.next_view();
        c.next_view();
        assert_eq!(c.mean().unwrap().views, 2, "empty views do not count");
    }

    #[test]
    fn clustered_mean_needs_two_views() {
        let mut c = Clustered::default();
        c.current().extend([1.0, 2.0]);
        assert!(c.mean().is_none());
        assert_eq!(c.rms(), rms(&[1.0, 2.0]));
    }
}
