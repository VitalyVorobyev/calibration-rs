//! Arrays, averages and the edge filter.

use super::Image;

/// A row-major array of `rows × cols` values.
pub(super) struct Grid {
    rows: usize,
    cols: usize,
    values: Vec<f64>,
}

impl Grid {
    pub(super) fn filled(rows: usize, cols: usize, value: f64) -> Self {
        Self {
            rows,
            cols,
            values: vec![value; rows * cols],
        }
    }

    pub(super) fn from_image(image: &Image<'_>) -> Self {
        Self {
            rows: image.height,
            cols: image.width,
            values: image.pixels.iter().map(|v| f64::from(*v)).collect(),
        }
    }

    pub(super) fn transposed(&self) -> Self {
        let mut out = Self::filled(self.cols, self.rows, 0.0);
        for row in 0..self.rows {
            for (col, value) in self.row(row).iter().enumerate() {
                out.values[col * self.rows + row] = *value;
            }
        }
        out
    }

    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    pub(super) fn cols(&self) -> usize {
        self.cols
    }

    pub(super) fn at(&self, row: usize, col: usize) -> f64 {
        self.values[row * self.cols + col]
    }

    pub(super) fn row(&self, row: usize) -> &[f64] {
        &self.values[row * self.cols..(row + 1) * self.cols]
    }

    pub(super) fn row_mut(&mut self, row: usize) -> &mut [f64] {
        &mut self.values[row * self.cols..(row + 1) * self.cols]
    }

    pub(super) fn column(&self, col: usize) -> Vec<f64> {
        (0..self.rows).map(|row| self.at(row, col)).collect()
    }
}

/// A Gaussian's derivative, positive where the image gets brighter downward.
pub(super) struct Kernel {
    taps: Vec<f64>,
}

impl Kernel {
    pub(super) fn new(sigma: f64) -> Self {
        let reach = (4.0 * sigma).ceil() as i32;
        let gauss = |x: f64| (-x * x / 2.0 / (sigma * sigma)).exp();
        let sum: f64 = (-reach..=reach).map(|x| gauss(f64::from(x))).sum();
        let taps = (-reach..=reach)
            .map(|x| f64::from(x) / (sigma * sigma) * gauss(f64::from(x)) / sum)
            .collect();
        Self { taps }
    }

    pub(super) fn len(&self) -> usize {
        self.taps.len()
    }

    /// The sum of the squared taps.
    pub(super) fn energy(&self) -> f64 {
        self.taps.iter().map(|k| k * k).sum()
    }

    pub(super) fn down_columns(&self, image: &Grid) -> Grid {
        let mut out = Grid::filled(image.rows, image.cols, 0.0);
        let reach = self.taps.len() / 2;
        for row in 0..image.rows {
            for (i, tap) in self.taps.iter().enumerate() {
                let from = (row + i).saturating_sub(reach).min(image.rows - 1);
                let source = image.row(from);
                for (value, pixel) in out.row_mut(row).iter_mut().zip(source) {
                    *value += tap * pixel;
                }
            }
        }
        out
    }
}

/// The mean over `half` columns either side; past the image its first and
/// last column repeat.
pub(super) fn box_mean(grid: &Grid, half: usize) -> Grid {
    let count = (2 * half + 1) as f64;
    let mut out = Grid::filled(grid.rows, grid.cols, 0.0);
    for row in 0..grid.rows {
        let source = grid.row(row);
        let at = |col: isize| source[col.clamp(0, source.len() as isize - 1) as usize];
        let reach = half as isize;
        let mut sum: f64 = (-reach..=reach).map(at).sum();
        for (col, value) in out.row_mut(row).iter_mut().enumerate() {
            *value = sum / count;
            sum += at(col as isize + reach + 1) - at(col as isize - reach);
        }
    }
    out
}

/// The image at the rows `centre + offset` of each column, interpolated with a
/// cubic (Catmull-Rom).
pub(super) fn gray_strip(image: &Grid, centre: &[f64], offsets: &[f64]) -> Grid {
    sample(image, centre, offsets, -1, 2, |f, m| match m {
        -1 => -0.5 * f + f * f - 0.5 * f * f * f,
        0 => 1.0 - 2.5 * f * f + 1.5 * f * f * f,
        1 => 0.5 * f + 2.0 * f * f - 1.5 * f * f * f,
        _ => -0.5 * f * f + 0.5 * f * f * f,
    })
}

/// The image's derivative at the rows `centre + offset` of each column. The
/// filter is evaluated at the fractional rows themselves: interpolating its
/// values between whole rows would pull every edge toward them.
pub(super) fn edge_strip(image: &Grid, centre: &[f64], offsets: &[f64], sigma: f64) -> Grid {
    let reach = (4.0 * sigma).ceil() as i32;
    let gauss = |x: f64| (-x * x / 2.0 / (sigma * sigma)).exp();
    let sum: f64 = (-reach..=reach).map(|x| gauss(f64::from(x))).sum();
    let scale = 1.0 / (sigma * sigma * sum);
    sample(image, centre, offsets, -reach, reach + 1, |f, m| {
        let x = f64::from(m) - f;
        x * gauss(x) * scale
    })
}

/// Weighted sums of the pixels `first..=last` rows from each sampled row.
/// `weight` gets the row's fraction and the distance in whole rows.
fn sample(
    image: &Grid,
    centre: &[f64],
    offsets: &[f64],
    first: i32,
    last: i32,
    weight: impl Fn(f64, i32) -> f64,
) -> Grid {
    let mut out = Grid::filled(offsets.len(), image.cols, 0.0);
    let bottom = image.rows as i64 - 1;
    for (row, offset) in offsets.iter().enumerate() {
        for (col, value) in out.row_mut(row).iter_mut().enumerate() {
            let y = centre[col] + offset;
            let (whole, fraction) = (y.floor() as i64, y - y.floor());
            *value = (first..=last)
                .map(|m| {
                    let from = (whole + i64::from(m)).clamp(0, bottom) as usize;
                    weight(fraction, m) * image.at(from, col)
                })
                .sum();
        }
    }
    out
}

pub(super) fn median(values: Vec<f64>) -> f64 {
    percentile(values, 0.5)
}

/// The value below which `share` of the values lie, interpolated between
/// neighbours; NaN of none.
pub(super) fn percentile(mut values: Vec<f64>, share: f64) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let position = share * (values.len() - 1) as f64;
    let index = position.floor() as usize;
    let (_, low, above) = values.select_nth_unstable_by(index, f64::total_cmp);
    let low = *low;
    let high = above.iter().copied().fold(f64::INFINITY, f64::min);
    if high.is_finite() {
        low + (high - low) * (position - index as f64)
    } else {
        low
    }
}
