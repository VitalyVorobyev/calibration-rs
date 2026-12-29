//! Where two laser lines cross on a surface, and how far apart they are
//! there.

use nalgebra::{Matrix3, SymmetricEigen, Vector3};
use serde::{Deserialize, Serialize};
use vision_calibration_core::Pt3;

use crate::Error;

/// The smallest sine of the angle between two lines that cross (17.5°).
/// Below it the point where they are nearest, and so what is compared,
/// slides along both.
const MIN_CROSSING_SINE: f64 = 0.3;

/// The fewest points of one line a local fit takes.
const MIN_FIT_POINTS: usize = 20;

/// How far a line must reach on each side of the crossing, as a share of
/// the half width: the fit is never read at the line's end or past it.
const MIN_REACH: f64 = 0.7;

/// Fits and moves until the crossing stays: three or four are usual.
const MAX_ITERATIONS: usize = 20;

/// The move along either line, as a share of the half width, below which
/// the crossing has settled. The distance changes with the square of what
/// is left: 10⁻¹² m on a radius of 50 mm.
const SETTLED: f64 = 1e-3;

/// The bandwidth of the error bar's autocovariance, metres along the line:
/// noise of points farther apart is taken as independent.
const BANDWIDTH_M: f64 = 0.004;

/// The error bar is corrected for the middle between white noise and noise
/// correlated over this distance along the line, metres. It is then about
/// 12 % high for white noise and 14 % low for noise correlated over 3 mm.
const CORRELATED_M: f64 = 0.0025;

/// Points of a line per block of the nearest-approach search.
const BLOCK: usize = 16;

/// One laser line on a surface: the points one camera measured on its own
/// laser's line, in one snap.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct LaserLine {
    /// The camera that saw the line.
    pub camera: usize,
    /// The line's points in order along it, metres, in one frame common to
    /// every line compared (the rig frame).
    #[cfg_attr(feature = "schemars", schemars(with = "Vec<[f64; 3]>"))]
    pub points: Vec<Pt3>,
}

impl LaserLine {
    /// The line camera `camera` measured at `points`.
    pub fn new(camera: usize, points: Vec<Pt3>) -> Self {
        Self { camera, points }
    }
}

/// What is fitted to a laser line near a crossing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum LineShape {
    /// A straight line: for a flat surface, such as a calibration target.
    #[default]
    Straight,
    /// A parabola: for a curved surface. On a cylinder of 50 mm radius
    /// straight lines over ±8 mm read a false 0.18 mm, parabolas over
    /// ±12 mm 2 µm.
    Curved,
}

/// How [`laser_crossings`] fits the lines near a crossing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct CrossingOptions {
    /// Each line is fitted within this distance of the crossing, metres
    /// (> 0). Default `0.008`, a compromise: a shorter line adds the noise of
    /// the line's centres, and a longer one averages away an error of the
    /// laser's sheet that changes along the line.
    pub half_width_m: f64,
    /// The shape fitted. Default [`LineShape::Straight`], for a flat
    /// target.
    pub shape: LineShape,
}

impl Default for CrossingOptions {
    fn default() -> Self {
        Self {
            half_width_m: 0.008,
            shape: LineShape::Straight,
        }
    }
}

impl CrossingOptions {
    /// `shape` fitted within `half_width_m` metres of the crossing.
    pub fn new(half_width_m: f64, shape: LineShape) -> Self {
        Self {
            half_width_m,
            shape,
        }
    }

    /// For a curved surface: parabolas over ±12 mm.
    pub fn curved() -> Self {
        Self::new(0.012, LineShape::Curved)
    }

    /// # Errors
    ///
    /// [`Error::InvalidInput`] for a half width that is not finite and
    /// positive.
    pub(in crate::analysis) fn validate(&self) -> Result<(), Error> {
        if self.half_width_m.is_finite() && self.half_width_m > 0.0 {
            Ok(())
        } else {
            Err(Error::invalid_input(format!(
                "half_width_m must be finite and > 0, got {}",
                self.half_width_m
            )))
        }
    }
}

/// Two laser lines where they cross: one point of the surface, measured by
/// two camera-laser pairs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct LaserCrossing {
    /// The two cameras, the lower index first.
    pub cameras: [usize; 2],
    /// The crossing, midway between the two fitted lines, metres, in the
    /// lines' frame.
    #[cfg_attr(feature = "schemars", schemars(with = "[f64; 3]"))]
    pub point: Pt3,
    /// The unit common perpendicular of the two lines, the surface's normal
    /// there, on the side of the frame's origin.
    pub normal: [f64; 3],
    /// The distance between the two lines along `normal`, metres: positive
    /// where the first camera's line is nearer the frame's origin.
    pub distance_m: f64,
    /// Standard deviation of `distance_m` from the noise of the points,
    /// metres. It allows for noise that is correlated over a few
    /// millimetres of the line. An error of the calibration is not in it.
    pub sigma_m: f64,
    /// The angle between the two lines, degrees, at most 90.
    pub angle_deg: f64,
    /// How near the crossing is seen to the laser's mirror reflection,
    /// degrees: the smallest
    /// [`mirror_angle_deg`](super::LaserSnapLine::mirror_angle_deg) of
    /// either line's points within the half width. `None` when it is not
    /// known, as always from [`laser_crossings`], which knows no lasers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mirror_angle_deg: Option<f64>,
}

/// The crossings of laser lines on a surface, and how far apart the lines
/// are at each.
///
/// Two camera-laser pairs whose lines cross both measure the point where
/// they do. With an exact calibration the lines meet; the distance between
/// them is the error a user of the rig sees there. It takes points only, so
/// it serves any snap of any object, a calibration target or not.
///
/// Near a crossing each line is fitted by the
/// [shape](CrossingOptions::shape) of `options`, and the distance is the
/// smallest one between the two fits, along their common perpendicular.
/// Every pair of lines is tried. There is at most one crossing per pair,
/// where the two come nearest, and none when
///
/// - they stay farther apart than the half width;
/// - they cross at less than 17.5°;
/// - either has fewer than 20 points within the half width, or does not
///   reach 0.7 of it on both sides of the crossing. A line is never
///   extrapolated.
///
/// The crossings are ordered by their cameras.
///
/// An error that every laser shares, such as a wrong scale, moves both lines
/// alike and does not show here.
///
/// # Errors
///
/// [`Error::InvalidInput`] for a half width that is not finite and
/// positive, a point that is not finite, or two lines of one camera.
pub fn laser_crossings(
    lines: &[LaserLine],
    options: &CrossingOptions,
) -> Result<Vec<LaserCrossing>, Error> {
    options.validate()?;
    let mut order: Vec<&LaserLine> = lines.iter().collect();
    order.sort_by_key(|line| line.camera);
    if let Some(pair) = order.windows(2).find(|w| w[0].camera == w[1].camera) {
        return Err(Error::invalid_input(format!(
            "camera {} has two laser lines; give one line per camera",
            pair[0].camera
        )));
    }
    if let Some(line) = order
        .iter()
        .find(|l| !l.points.iter().all(|p| p.iter().all(|v| v.is_finite())))
    {
        return Err(Error::invalid_input(format!(
            "the laser line of camera {} has a point that is not finite",
            line.camera
        )));
    }
    let blocks: Vec<Vec<Block>> = order.iter().map(|l| Block::of(&l.points)).collect();
    let mut crossings = Vec::new();
    for (i, a) in order.iter().enumerate() {
        for (j, b) in order.iter().enumerate().skip(i + 1) {
            let near = nearest_points(
                (&a.points, &blocks[i]),
                (&b.points, &blocks[j]),
                options.half_width_m,
            );
            let Some(near) = near else { continue };
            crossings.extend(cross([a, b], near, options));
        }
    }
    Ok(crossings)
}

/// A run of a line's points and the ball around them.
struct Block {
    start: usize,
    end: usize,
    centre: Pt3,
    radius: f64,
}

impl Block {
    fn of(points: &[Pt3]) -> Vec<Self> {
        points
            .chunks(BLOCK)
            .enumerate()
            .map(|(k, chunk)| {
                let sum: Vector3<f64> = chunk.iter().map(|p| p.coords).sum();
                let centre = Pt3::from(sum / chunk.len() as f64);
                let radius = chunk
                    .iter()
                    .map(|p| (p - centre).norm())
                    .fold(0.0, f64::max);
                let start = k * BLOCK;
                Self {
                    start,
                    end: start + chunk.len(),
                    centre,
                    radius,
                }
            })
            .collect()
    }
}

/// The nearest point of each line to the other; `None` when they stay
/// `limit` or more apart. Blocks too far apart to hold a nearer pair are not
/// searched, which leaves a few hundred of a pair's half million distances.
fn nearest_points(
    (a, blocks_a): (&[Pt3], &[Block]),
    (b, blocks_b): (&[Pt3], &[Block]),
    limit: f64,
) -> Option<[Pt3; 2]> {
    let mut candidates: Vec<(f64, &Block, &Block)> = blocks_a
        .iter()
        .flat_map(|x| blocks_b.iter().map(move |y| (x, y)))
        .map(|(x, y)| ((x.centre - y.centre).norm() - x.radius - y.radius, x, y))
        .filter(|(bound, ..)| *bound < limit)
        .collect();
    candidates.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut best = limit;
    let mut found = None;
    for (bound, x, y) in candidates {
        if bound >= best {
            break;
        }
        for p in &a[x.start..x.end] {
            for q in &b[y.start..y.end] {
                let distance = (p - q).norm();
                if distance < best {
                    best = distance;
                    found = Some([*p, *q]);
                }
            }
        }
    }
    found
}

/// The crossing of two lines, the search started at the points `near`.
fn cross(
    lines: [&LaserLine; 2],
    near: [Pt3; 2],
    options: &CrossingOptions,
) -> Option<LaserCrossing> {
    let width = options.half_width_m;
    let mut at = near;
    for _ in 0..MAX_ITERATIONS {
        let a = LocalFit::new(&lines[0].points, at[0], options)?;
        let b = LocalFit::new(&lines[1].points, at[1], options)?;
        let across = a.direction.cross(&b.direction);
        let sine = across.norm();
        if sine < MIN_CROSSING_SINE {
            return None;
        }
        // The nearest points `a + s u_a` and `b + t u_b` of the tangents.
        let gap = b.position - a.position;
        let step_a = gap.cross(&b.direction).dot(&across) / (sine * sine);
        let step_b = gap.cross(&a.direction).dot(&across) / (sine * sine);
        at = [
            a.position + a.direction * step_a,
            b.position + b.direction * step_b,
        ];
        if step_a.abs().max(step_b.abs()) > SETTLED * width {
            continue;
        }
        if !(a.reaches_both_sides() && b.reaches_both_sides()) {
            return None;
        }
        let point = nalgebra::center(&at[0], &at[1]);
        let mut normal = across / sine;
        if normal.dot(&point.coords) > 0.0 {
            normal = -normal;
        }
        let distance = (at[0] - at[1]).dot(&normal);
        if distance.abs() > width {
            return None;
        }
        return Some(LaserCrossing {
            cameras: [lines[0].camera, lines[1].camera],
            point,
            normal: normal.into(),
            distance_m: distance,
            sigma_m: (a.variance(&normal) + b.variance(&normal)).sqrt(),
            angle_deg: sine.atan2(a.direction.dot(&b.direction).abs()).to_degrees(),
            mirror_angle_deg: None,
        });
    }
    None
}

/// The powers of the arc coordinate a shape is fitted with.
fn basis(shape: LineShape, t: f64) -> Vector3<f64> {
    match shape {
        LineShape::Straight => Vector3::new(1.0, t, 0.0),
        LineShape::Curved => Vector3::new(1.0, t, t * t),
    }
}

/// A line fitted around one of its points, the centre: each coordinate a
/// polynomial of the arc coordinate `t`, the distance from the centre along
/// the points' principal direction over the half width.
struct LocalFit<'a> {
    options: &'a CrossingOptions,
    /// The points within the half width: `t` and the offset from the
    /// centre, in order of `t`.
    points: Vec<(f64, Vector3<f64>)>,
    /// Column `k` holds the coefficients of `tᵏ`, metres.
    coefficients: Matrix3<f64>,
    /// `(Xᵀ X)⁻¹` of the fit's design.
    inverse: Matrix3<f64>,
    /// The fitted line at the centre's `t = 0`.
    position: Pt3,
    /// Its unit direction there.
    direction: Vector3<f64>,
}

impl<'a> LocalFit<'a> {
    /// The fit around `centre`; `None` with too few points, or points that
    /// form no line.
    fn new(points: &[Pt3], centre: Pt3, options: &'a CrossingOptions) -> Option<Self> {
        let width = options.half_width_m;
        let near: Vec<Vector3<f64>> = points
            .iter()
            .map(|p| p - centre)
            .filter(|q| q.norm() < width)
            .collect();
        if near.len() < MIN_FIT_POINTS {
            return None;
        }
        let mean = near.iter().sum::<Vector3<f64>>() / near.len() as f64;
        let scatter: Matrix3<f64> = near
            .iter()
            .map(|q| (q - mean) * (q - mean).transpose())
            .sum();
        let eigen = SymmetricEigen::new(scatter);
        let principal = eigen.eigenvectors.column(eigen.eigenvalues.imax());
        let mut points: Vec<(f64, Vector3<f64>)> = near
            .into_iter()
            .map(|q| (q.dot(&principal) / width, q))
            .collect();
        points.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut normal = Matrix3::zeros();
        let mut moments = Matrix3::zeros();
        for (t, q) in &points {
            let x = basis(options.shape, *t);
            normal += x * x.transpose();
            moments += q * x.transpose();
        }
        if options.shape == LineShape::Straight {
            // The unused power: its coefficients come out zero.
            normal[(2, 2)] = 1.0;
        }
        let inverse = normal.cholesky()?.inverse();
        let coefficients = moments * inverse;
        let direction = coefficients.column(1).try_normalize(0.0)?;
        Some(Self {
            options,
            points,
            coefficients,
            inverse,
            position: centre + coefficients.column(0),
            direction,
        })
    }

    fn reaches_both_sides(&self) -> bool {
        let first = self.points.first().map_or(0.0, |p| p.0);
        let last = self.points.last().map_or(0.0, |p| p.0);
        first <= -MIN_REACH && last >= MIN_REACH
    }

    /// The variance of the fitted line at the centre along `normal`, for
    /// noise that may be correlated along the line: Newey and West's
    /// estimate with Bartlett weights, over what it keeps of the variance
    /// on a line this short.
    fn variance(&self, normal: &Vector3<f64>) -> f64 {
        let n = self.points.len();
        let length = (self.points[n - 1].0 - self.points[0].0) * self.options.half_width_m;
        let points_over = |metres: f64| (metres * (n - 1) as f64 / length).round() as usize;
        let bandwidth = points_over(BANDWIDTH_M).min(n / 3) + 1;

        let along = self.coefficients.tr_mul(normal);
        let x: Vec<Vector3<f64>> = self
            .points
            .iter()
            .map(|(t, _)| basis(self.options.shape, *t))
            .collect();
        // The weight of each point in the fitted value at the centre.
        let weights: Vec<f64> = x.iter().map(|x| (self.inverse.row(0) * x)[0]).collect();
        let estimate = banded(n, bandwidth, |i, j| {
            let error = |i: usize| weights[i] * (self.points[i].1.dot(normal) - along.dot(&x[i]));
            error(i) * error(j)
        });
        let kept = |run| self.kept(&x, &weights, bandwidth, run);
        let correlated = points_over(CORRELATED_M).max(1);
        estimate.max(0.0) / (kept(1) * kept(correlated)).sqrt()
    }

    /// The expected share of the variance that the estimate of
    /// [`variance`](Self::variance) keeps, for noise that is the running
    /// mean of `run` independent values (1: white noise). It is below 1
    /// because the fit follows part of the noise, more of it the longer
    /// the noise is correlated.
    ///
    /// With the noise's correlation `R`, the design `X`, the residual maker
    /// `M = 1 − X (XᵀX)⁻¹ Xᵀ` and the estimate `eᵀ B e` over the residuals,
    /// the expected estimate is `tr(B M R M)`, the variance `wᵀ R w`.
    fn kept(&self, x: &[Vector3<f64>], weights: &[f64], bandwidth: usize, run: usize) -> f64 {
        let n = x.len();
        let zero = Matrix3::<f64>::zeros();
        let (mut xbx, mut xrx, mut xrbx) = (zero, zero, zero);
        for i in 0..n {
            let (mut bx, mut rx) = (Vector3::zeros(), Vector3::zeros());
            for j in around(i, bandwidth, n) {
                bx += x[j] * (bartlett(i, j, bandwidth) * weights[i] * weights[j]);
            }
            for j in around(i, run, n) {
                rx += x[j] * bartlett(i, j, run);
            }
            xbx += x[i] * bx.transpose();
            xrx += x[i] * rx.transpose();
            xrbx += rx * bx.transpose();
        }
        let br = banded(n, bandwidth.min(run), |i, j| {
            // `banded` applies the weight of the narrower of the two.
            let other = bartlett(i, j, bandwidth.max(run));
            weights[i] * weights[j] * other
        });
        let expected = br - 2.0 * (self.inverse * xrbx).trace()
            + (self.inverse * xrx * self.inverse * xbx).trace();
        expected / banded(n, run, |i, j| weights[i] * weights[j])
    }
}

/// The Bartlett weight of points `i` and `j`: 1 at `i = j`, falling to zero
/// `width` points away. It is also the correlation of a running mean of
/// `width` independent values.
fn bartlett(i: usize, j: usize, width: usize) -> f64 {
    1.0 - i.abs_diff(j) as f64 / width as f64
}

/// The indices below `n` less than `width` from `i`.
fn around(i: usize, width: usize, n: usize) -> std::ops::Range<usize> {
    (i + 1).saturating_sub(width)..(i + width).min(n)
}

/// `Σᵢⱼ bartlett(i, j, width) · term(i, j)` over `n` points, for a symmetric
/// `term`.
fn banded(n: usize, width: usize, term: impl Fn(usize, usize) -> f64) -> f64 {
    (0..n)
        .map(|i| {
            let off: f64 = (i + 1..(i + width).min(n))
                .map(|j| bartlett(i, j, width) * term(i, j))
                .sum();
            term(i, i) + 2.0 * off
        })
        .sum()
}
