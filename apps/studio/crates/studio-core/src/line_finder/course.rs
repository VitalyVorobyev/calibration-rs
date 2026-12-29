//! The line's smooth course: a parabola that outliers do not pull.

use super::Pair;
use super::filters::{median, percentile};

/// Columns over which the fit's coordinate changes by one.
const SPAN: f64 = 360.0;
/// The fewest unsaturated columns a course is fitted to.
const MIN_COLUMNS: usize = 40;
/// Blocks of columns whose medians start the fit.
const BLOCKS: usize = 12;
/// The residual at which a column's weight halves at the end of the fit, px.
const SCALE: f64 = 0.15;

pub(super) struct Course {
    middle: f64,
    /// Of `t²`, `t` and 1, `t = (column − middle) / SPAN`.
    coefficients: [f64; 3],
}

impl Course {
    pub(super) fn at(&self, col: f64) -> f64 {
        parabola(&self.coefficients, (col - self.middle) / SPAN)
    }
}

fn parabola(c: &[f64; 3], t: f64) -> f64 {
    (c[0] * t + c[1]) * t + c[2]
}

/// The course of one pair per column, and the line's usual width along it.
/// The fit listens most to columns where the line is as narrow as it gets and
/// as bright as around it (paper, not ink): beside glare it is wider and
/// pulled aside. `None` when too few columns are unsaturated.
pub(super) fn fit(first: &[(usize, Pair)], saturated: f64) -> Option<(Course, f64)> {
    let clean: Vec<usize> = (0..first.len())
        .filter(|i| first[*i].1.peak < saturated)
        .collect();
    if clean.len() < MIN_COLUMNS {
        return None;
    }
    let widths = clean.iter().map(|i| first[*i].1.width).collect();
    let narrow = percentile(widths, 0.35);
    let samples: Vec<Sample> = clean
        .iter()
        .map(|i| {
            let (col, pair) = first[*i];
            let around = first
                .iter()
                .filter(|(other, _)| other.abs_diff(col) <= 20)
                .map(|(_, other)| other.peak)
                .collect();
            let bright = (pair.peak / percentile(around, 0.9).max(1.0)).clamp(0.1, 1.0);
            let excess = (pair.width - narrow).max(0.0) / 0.35;
            Sample {
                t: col as f64,
                y: pair.centre,
                weight: bright * bright / (1.0 + excess * excess),
            }
        })
        .collect();
    let course = robust_parabola(samples)?;
    let along: Vec<f64> = clean
        .iter()
        .map(|i| &first[*i])
        .filter(|(col, pair)| (pair.centre - course.at(*col as f64)).abs() < 0.4)
        .map(|(_, pair)| pair.width)
        .collect();
    let usual = if along.is_empty() {
        narrow
    } else {
        median(along)
    };
    Some((course, usual))
}

struct Sample {
    t: f64,
    y: f64,
    weight: f64,
}

/// Started from the best parabola through any three block medians, then
/// reweighted with a shrinking scale.
fn robust_parabola(mut samples: Vec<Sample>) -> Option<Course> {
    let middle = samples.iter().map(|s| s.t).sum::<f64>() / samples.len() as f64;
    for sample in &mut samples {
        sample.t = (sample.t - middle) / SPAN;
    }
    let extent = samples.last()?.t - samples.first()?.t;

    let (size, larger) = (samples.len() / BLOCKS, samples.len() % BLOCKS);
    let mut knots = Vec::with_capacity(BLOCKS);
    let mut start = 0;
    for block in 0..BLOCKS {
        let end = start + size + usize::from(block < larger);
        let of =
            |value: fn(&Sample) -> f64| median(samples[start..end].iter().map(value).collect());
        knots.push((of(|s| s.t), of(|s| s.y)));
        start = end;
    }
    let mut best: Option<(f64, [f64; 3])> = None;
    for a in 0..BLOCKS {
        for b in a + 1..BLOCKS {
            for c in b + 1..BLOCKS {
                if knots[c].0 - knots[a].0 < 0.35 * extent {
                    continue;
                }
                let through = parabola_through(knots[a], knots[b], knots[c]);
                let support: f64 = samples
                    .iter()
                    .map(|s| s.weight / square(1.0 + square(residual(&through, s) / 0.5)))
                    .sum();
                let better = best.is_none_or(|(highest, _)| support > highest);
                if through[0].abs() < 40.0 && better {
                    best = Some((support, through));
                }
            }
        }
    }
    let (_, mut coefficients) = best?;
    for step in 0..40 {
        let scale = SCALE.max(0.8f64.powi(step));
        coefficients = weighted_parabola(&samples, |s| {
            s.weight / square(1.0 + square(residual(&coefficients, s) / scale))
        })?;
    }
    Some(Course {
        middle,
        coefficients,
    })
}

fn square(x: f64) -> f64 {
    x * x
}

fn residual(c: &[f64; 3], s: &Sample) -> f64 {
    s.y - parabola(c, s.t)
}

fn parabola_through(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> [f64; 3] {
    let ab = (b.1 - a.1) / (b.0 - a.0);
    let bc = (c.1 - b.1) / (c.0 - b.0);
    let second = (bc - ab) / (c.0 - a.0);
    let first = ab - second * (a.0 + b.0);
    [second, first, a.1 - (second * a.0 + first) * a.0]
}

/// Weighted least squares; `None` when the samples leave a parabola open.
fn weighted_parabola(samples: &[Sample], weight: impl Fn(&Sample) -> f64) -> Option<[f64; 3]> {
    // Rows are measured from a sample's: the normal equations then keep the
    // digits a large row number would take.
    let origin = samples.first()?.y;
    let mut m = [[0.0; 4]; 3];
    for s in samples {
        let w = weight(s);
        let basis = [s.t * s.t, s.t, 1.0];
        for i in 0..3 {
            for j in 0..3 {
                m[i][j] += w * basis[i] * basis[j];
            }
            m[i][3] += w * basis[i] * (s.y - origin);
        }
    }
    for i in 0..3 {
        let pivot = (i..3).max_by(|a, b| m[*a][i].abs().total_cmp(&m[*b][i].abs()))?;
        m.swap(i, pivot);
        if m[i][i].abs() < 1e-12 {
            return None;
        }
        for row in 0..3 {
            if row != i {
                let factor = m[row][i] / m[i][i];
                let pivot_row = m[i];
                for (value, from) in m[row].iter_mut().zip(pivot_row) {
                    *value -= factor * from;
                }
            }
        }
    }
    Some([
        m[0][3] / m[0][0],
        m[1][3] / m[1][1],
        m[2][3] / m[2][2] + origin,
    ])
}
