//! The true line where a second one runs beside it.

use super::course::Course;
use super::filters::{Grid, box_mean, gray_strip, median, percentile};
use super::{Chosen, FINE, Kind, REACH, Settings};

/// Rows either side of the course that the two lines are fitted over.
const FITTED: f64 = 8.0;
/// Columns from which the clean profile and the spacing are taken, at least.
const MIN_CLEAN: usize = 40;
const MIN_WIDE: usize = 20;

/// Fits two lines where the found one is wider than usual or pulled toward
/// the laser, and takes the one away from the laser. A column where that line
/// is too faint, or off the course, is glare.
pub(super) fn tell_apart(
    image: &Grid,
    course: &Course,
    usual: f64,
    offsets: &[f64],
    s: &Settings,
    chosen: &mut [Chosen],
) {
    let side = s.laser_side.sign();
    let extra = |c: &Chosen| c.pair.width - usual;
    let open = |c: &Chosen| c.kind != Kind::OffCourse && c.pair.peak < s.saturated;
    let pulled = |c: &Chosen| side * c.aside > s.split_shift;
    let look: Vec<usize> = (0..chosen.len())
        .filter(|i| {
            let c = &chosen[*i];
            open(c) && (extra(c) > s.split_width || pulled(c))
        })
        .collect();
    if look.is_empty() {
        return;
    }
    let along: Vec<f64> = (0..image.cols()).map(|col| course.at(col as f64)).collect();
    let strip = Strip::new(image, &along, offsets, s);
    let clean: Vec<(usize, f64)> = chosen
        .iter()
        .filter(|c| open(c) && extra(c).abs() < 0.15 && c.aside.abs() < 0.6)
        .map(|c| (c.col, c.aside))
        .collect();
    let wide: Vec<usize> = chosen
        .iter()
        .filter(|c| {
            open(c)
                && extra(c) < 2.0 * s.glare_width + 1.0
                && (extra(c) > s.glare_width || pulled(c))
        })
        .map(|c| c.col)
        .collect();
    let Some(profile) = strip.profile(&clean) else {
        return;
    };
    if wide.len() < MIN_WIDE {
        return;
    }

    // One spacing for the image: the one that explains the widened columns.
    let some: Vec<usize> = wide
        .iter()
        .copied()
        .step_by((wide.len() / 60).max(1))
        .collect();
    let mut spacing = (f64::INFINITY, 0.0);
    for step in 0..17 {
        let distance = 0.8 + 0.2 * f64::from(step);
        let pair = TwoLines::new(&profile, offsets, side * distance);
        let misfit = some
            .iter()
            .map(|col| pair.fit(&strip, *col).misfit.min(0.3))
            .sum();
        if misfit < spacing.0 {
            spacing = (misfit, distance);
        }
    }
    let pair = TwoLines::new(&profile, offsets, side * spacing.1);
    for i in look {
        let found = &mut chosen[i];
        let fit = pair.fit(&strip, found.col);
        if fit.line >= s.split_share * fit.second && fit.centre.abs() < s.split_reach {
            found.kind = Kind::ToldApart;
            found.pair.centre = along[found.col] + fit.centre;
        } else {
            found.kind = Kind::Glare;
        }
    }
}

/// The image straightened along the course and averaged along it, each column
/// above its own background.
struct Strip<'a> {
    offsets: &'a [f64],
    gray: Vec<Vec<f64>>,
    saturated: Grid,
}

impl<'a> Strip<'a> {
    fn new(image: &Grid, along: &[f64], offsets: &'a [f64], s: &Settings) -> Self {
        let averaged = box_mean(&gray_strip(image, along, offsets), s.half);
        let gray = (0..image.cols())
            .map(|col| {
                let column = averaged.column(col);
                let background = percentile(column.clone(), 0.2);
                column.into_iter().map(|v| v - background).collect()
            })
            .collect();
        let mut saturated = Grid::filled(offsets.len(), image.cols(), 0.0);
        for (row, offset) in offsets.iter().enumerate() {
            for (col, value) in saturated.row_mut(row).iter_mut().enumerate() {
                let from = (along[col] + offset)
                    .floor()
                    .clamp(0.0, image.rows() as f64 - 2.0);
                let from = from as usize;
                if image.at(from, col).max(image.at(from + 1, col)) >= s.saturated {
                    *value = 1.0;
                }
            }
        }
        Self {
            offsets,
            gray,
            saturated: box_mean(&saturated, s.half),
        }
    }

    /// The line's profile in the clean columns (column, centre), centred and
    /// with a peak of about 1.
    fn profile(&self, clean: &[(usize, f64)]) -> Option<Vec<f64>> {
        let centred: Vec<Vec<f64>> = clean
            .iter()
            .filter_map(|(col, centre)| {
                let column = &self.gray[*col];
                let end = [column[0], column[column.len() - 1]];
                let shifted: Vec<f64> = self
                    .offsets
                    .iter()
                    .map(|offset| read(column, offset + centre, end))
                    .collect();
                let peak = shifted.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                (peak > 3.0).then(|| shifted.iter().map(|v| v / peak).collect())
            })
            .collect();
        (centred.len() >= MIN_CLEAN).then(|| {
            (0..self.offsets.len())
                .map(|row| median(centred.iter().map(|p| p[row]).collect()))
                .collect()
        })
    }
}

/// A curve sampled at the strip's offsets, read between its samples; `end`
/// holds its values before the first and after the last.
fn read(curve: &[f64], offset: f64, end: [f64; 2]) -> f64 {
    let position = (offset + REACH) / FINE;
    if position < 0.0 {
        return end[0];
    }
    let index = position.floor() as usize;
    if index + 1 >= curve.len() {
        let last = curve.len() - 1;
        return if position > last as f64 {
            end[1]
        } else {
            curve[last]
        };
    }
    let part = position - index as f64;
    curve[index] * (1.0 - part) + curve[index + 1] * part
}

struct Fit {
    centre: f64,
    /// The two lines' strengths, neither negative.
    line: f64,
    second: f64,
    misfit: f64,
}

/// The profile at every tried centre, and once more beside it.
struct TwoLines {
    tried: Vec<(f64, Vec<f64>, Vec<f64>)>,
}

impl TwoLines {
    fn new(profile: &[f64], offsets: &[f64], apart: f64) -> Self {
        let shifted = |by: f64| {
            offsets
                .iter()
                .map(|offset| read(profile, offset - by, [0.0, 0.0]))
                .collect()
        };
        let tried = (0..51)
            .map(|i| {
                let centre = -2.5 + 0.1 * f64::from(i);
                (centre, shifted(centre), shifted(centre + apart))
            })
            .collect();
        Self { tried }
    }

    fn fit(&self, strip: &Strip<'_>, col: usize) -> Fit {
        let column = &strip.gray[col];
        let peak = column.iter().copied().fold(3.0, f64::max);
        let used: Vec<(usize, f64)> = strip
            .offsets
            .iter()
            .enumerate()
            .filter(|(row, offset)| offset.abs() < FITTED && strip.saturated.at(*row, col) <= 1e-9)
            .map(|(row, _)| (row, column[row] / peak))
            .collect();
        let yy: f64 = used.iter().map(|(_, y)| y * y).sum();
        let mut best = Fit {
            centre: 0.0,
            line: 0.0,
            second: 0.0,
            misfit: f64::INFINITY,
        };
        for (centre, a, b) in &self.tried {
            let (mut aa, mut bb, mut ab, mut ay, mut by) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for (row, y) in &used {
                let (a, b) = (a[*row], b[*row]);
                aa += a * a;
                bb += b * b;
                ab += a * b;
                ay += a * y;
                by += b * y;
            }
            let determinant = (aa * bb - ab * ab).max(1e-9);
            let mut line = (bb * ay - ab * by) / determinant;
            let mut second = (aa * by - ab * ay) / determinant;
            if line < 0.0 {
                (line, second) = (0.0, by / bb.max(1e-9));
            } else if second < 0.0 {
                (line, second) = (ay / aa.max(1e-9), 0.0);
            }
            let misfit = yy - 2.0 * line * ay - 2.0 * second * by
                + line * line * aa
                + second * second * bb
                + 2.0 * line * second * ab;
            if misfit < best.misfit {
                best = Fit {
                    centre: *centre,
                    line,
                    second,
                    misfit,
                };
            }
        }
        best
    }
}
