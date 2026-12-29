//! Finds a laser's line in an image: one centre per column (or row).
//!
//! The line is a pair of opposite edges a few pixels apart that runs smoothly
//! through the image. How bright it is does not matter: on a dark part of a
//! target it is dim and still the line. Three things are told from it:
//!
//! - **a second line beside it**. Under a clear cover part of the light
//!   scatters at the cover's top, on the laser's side of the true line and at
//!   the same distance all along one image. Where the two run together, both
//!   are fitted, each with the profile the line has in the clean parts of the
//!   same image ([`Kind::ToldApart`]);
//! - **glare** that hides the line: it is saturated, or the true line is too
//!   faint beside the second one ([`Kind::Glare`]);
//! - **signal off the line's smooth course**: a display's frame, an object
//!   behind the target ([`Kind::OffCourse`]).
//!
//! A column where no pair of edges can be measured has no point; nothing is
//! interpolated between columns.
//!
//! A plain image goes in and points come out: no calibration, no random
//! numbers, no type of the calibration library.

mod course;
mod filters;
mod glare;
mod path;

use filters::{Grid, Kernel, box_mean};

/// Rows the straightened strip reaches either side of the path, and its step,
/// in pixels.
const REACH: f64 = 12.0;
const FINE: f64 = 0.25;

/// An 8-bit grayscale image, row-major and without padding.
#[derive(Debug, Clone, Copy)]
pub struct Image<'a> {
    width: usize,
    height: usize,
    pixels: &'a [u8],
}

impl<'a> Image<'a> {
    /// `None` unless `pixels` holds `width × height` bytes.
    pub fn new(width: usize, height: usize, pixels: &'a [u8]) -> Option<Self> {
        (pixels.len() == width * height).then_some(Self {
            width,
            height,
            pixels,
        })
    }
}

/// How the line runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scan {
    /// Mostly left to right: one point per column.
    Columns,
    /// Mostly up and down: one point per row.
    Rows,
}

/// Where the laser is, seen in the image, and so on which side of the line
/// the second one from a cover's top lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaserSide {
    /// Toward row 0 (column 0 when scanning rows).
    Smaller,
    /// Toward the last row (or column).
    Larger,
    /// Not known, or no cover: no second line is looked for.
    Unknown,
}

impl LaserSide {
    fn sign(self) -> f64 {
        match self {
            Self::Smaller => -1.0,
            Self::Larger => 1.0,
            Self::Unknown => 0.0,
        }
    }
}

/// What the line lies on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Surface {
    /// One plane, such as a calibration target: the line is a smooth arc, and
    /// what leaves it is not on the plane.
    Flat,
    /// An object of any shape: the line may bend, jump and end. No second
    /// line is looked for.
    Any,
}

/// The finder's settings. Lengths are pixels, noise is the image's own.
#[derive(Debug, Clone, Copy)]
pub struct Settings {
    pub scan: Scan,
    pub laser_side: LaserSide,
    pub surface: Surface,
    /// Sigma of the edge filter.
    pub sigma: f64,
    /// Columns averaged either side for one centre.
    pub half: usize,
    /// The weakest edge accepted, in units of the averaged noise.
    pub floor: f64,
    /// The same for the column itself (± 2 columns), so that its neighbours
    /// cannot stand in for it.
    pub here: f64,
    /// The least and largest distance between the two edges.
    pub width: [f64; 2],
    /// Gray level from which a pixel counts as saturated.
    pub saturated: f64,
    /// How much wider than the image's usual line is glare, where the two
    /// lines are not told apart.
    pub glare_width: f64,
    /// A second line is looked for where the line is this much wider than
    /// usual, or lies `split_shift` off its course toward the laser.
    pub split_width: f64,
    pub split_shift: f64,
    /// The true line's least strength, as a part of the second line's.
    pub split_share: f64,
    /// How far from the smooth course a line told apart may lie.
    pub split_reach: f64,
    /// A run of columns belongs to the line if `min_run` of them lie this near
    /// the smooth course.
    pub on_course: f64,
    pub min_run: usize,
    /// A larger step between neighbouring columns starts another run.
    pub max_step: f64,
}

impl Settings {
    /// For a flat target.
    pub fn new(scan: Scan, laser_side: LaserSide) -> Self {
        Self {
            scan,
            laser_side,
            surface: Surface::Flat,
            sigma: 1.05,
            half: 7,
            floor: 4.0,
            here: 1.5,
            width: [1.5, 8.0],
            saturated: 250.0,
            glare_width: 1.0,
            split_width: 0.3,
            split_shift: 0.5,
            split_share: 0.3,
            split_reach: 1.0,
            on_course: 0.5,
            min_run: 8,
            max_step: 1.0,
        }
    }
}

/// What a point was found to be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Line,
    /// The true line, told apart from a second one beside it.
    ToldApart,
    Glare,
    OffCourse,
}

/// The signal measured in one column (one row when scanning rows).
#[derive(Debug, Clone, Copy)]
pub struct Point {
    pub x: f64,
    pub y: f64,
    /// Distance between the two edges, before a second line was told apart.
    pub width: f64,
    /// The brightest gray level between them, averaged along the line.
    pub peak: f64,
    pub kind: Kind,
}

impl Point {
    /// Whether the point is a measurement of the laser's line.
    pub fn is_line(&self) -> bool {
        matches!(self.kind, Kind::Line | Kind::ToldApart)
    }
}

/// A pair of opposite edges in one column.
#[derive(Clone, Copy)]
struct Pair {
    centre: f64,
    width: f64,
    /// The weaker edge, in units of the averaged noise.
    strength: f64,
    peak: f64,
}

/// The chosen pair of a column, and its distance from the smooth course (its
/// row where there is none).
struct Chosen {
    col: usize,
    pair: Pair,
    aside: f64,
    kind: Kind,
}

/// Every column's signal in column order, whatever it is; keep the points
/// with [`Point::is_line`]. Empty when the image shows no line.
pub fn find(image: Image<'_>, settings: &Settings) -> Vec<Point> {
    let grid = match settings.scan {
        Scan::Columns => Grid::from_image(&image),
        Scan::Rows => Grid::from_image(&image).transposed(),
    };
    find_along_columns(&grid, settings)
        .unwrap_or_default()
        .into_iter()
        .map(|found| {
            let (along, across) = (found.col as f64, found.pair.centre);
            let (x, y) = match settings.scan {
                Scan::Columns => (along, across),
                Scan::Rows => (across, along),
            };
            Point {
                x,
                y,
                width: found.pair.width,
                peak: found.pair.peak,
                kind: found.kind,
            }
        })
        .collect()
}

fn find_along_columns(image: &Grid, s: &Settings) -> Option<Vec<Chosen>> {
    let kernel = Kernel::new(s.sigma);
    if image.cols() < 40 || image.rows() < kernel.len() {
        return None;
    }
    let near = box_mean(&kernel.down_columns(image), 2);
    let sample: Vec<f64> = (0..near.rows())
        .step_by(3)
        .flat_map(|row| near.row(row).iter().map(|v| v.abs()))
        .collect();
    // Not below what the gray levels' rounding gives.
    let rounding = (kernel.energy() / 60.0).sqrt();
    let noise = (1.4826 * filters::median(sample)).max(rounding);

    let path = path::smooth_path(&near, noise, s.surface == Surface::Any);
    let offsets = offsets();
    let strip = StripFinder {
        image,
        offsets: &offsets,
        noise,
        settings: s,
    };
    let columns = strip.pairs_along(&path);
    if s.surface == Surface::Any {
        return Some(follow(&columns, &path, s));
    }
    // Twice: along the coarse path, then along the smooth course found with
    // it. The centres then do not depend on the path, whose way is arbitrary
    // by a row or two where the line is wide or faint.
    let (course, _) = course::fit(&nearest(&columns, &path), s.saturated)?;
    let along: Vec<f64> = (0..image.cols()).map(|col| course.at(col as f64)).collect();
    let columns = strip.pairs_along(&along);
    let (course, usual) = course::fit(&nearest(&columns, &along), s.saturated)?;

    let mut chosen: Vec<Chosen> = columns
        .iter()
        .map(|(col, pairs)| {
            let aside = |p: &Pair| p.centre - course.at(*col as f64);
            let score =
                |p: &Pair| p.strength / 20.0 - aside(p).abs() / 0.3 - (p.width - usual).abs() / 0.7;
            let pair = *best_by(pairs, score);
            Chosen {
                col: *col,
                pair,
                aside: aside(&pair),
                kind: Kind::OffCourse,
            }
        })
        .collect();
    mark_the_line(&mut chosen, s);
    for found in &mut chosen {
        let hidden = found.pair.peak >= s.saturated || found.pair.width - usual > s.glare_width;
        if found.kind == Kind::Line && hidden {
            found.kind = Kind::Glare;
        }
    }
    if s.laser_side != LaserSide::Unknown {
        glare::tell_apart(image, &course, usual, &offsets, s, &mut chosen);
    }
    Some(chosen)
}

/// Every column's admissible pairs of edges, for the columns that have one.
type Columns = Vec<(usize, Vec<Pair>)>;

/// Measures the image straightened along some way through its columns.
struct StripFinder<'a> {
    image: &'a Grid,
    offsets: &'a [f64],
    noise: f64,
    settings: &'a Settings,
}

impl StripFinder<'_> {
    fn pairs_along(&self, along: &[f64]) -> Columns {
        let (s, offsets) = (self.settings, self.offsets);
        let edges = filters::edge_strip(self.image, along, offsets, s.sigma);
        let gray = filters::gray_strip(self.image, along, offsets);
        let (wide, own) = (box_mean(&edges, s.half), box_mean(&edges, 2));
        let threshold = s.floor * self.noise * (5.0 / (2 * s.half + 1) as f64).sqrt();
        // The strongest value of `grid` within `reach` of an offset.
        let strongest = |grid: &Grid, col: usize, at: f64, reach: f64, sign: f64| {
            offsets
                .iter()
                .enumerate()
                .filter(|(_, off)| (*off - at).abs() <= reach)
                .map(|(row, _)| sign * grid.at(row, col))
                .fold(0.0, f64::max)
        };
        (0..self.image.cols())
            .filter_map(|col| {
                let pairs: Vec<Pair> = pairs_of(&wide.column(col), offsets, threshold, s)
                    .into_iter()
                    .filter(|p| {
                        let rise = strongest(&own, col, p.centre - p.width / 2.0, 1.0, 1.0);
                        let fall = strongest(&own, col, p.centre + p.width / 2.0, 1.0, -1.0);
                        rise.min(fall) > s.here * self.noise
                    })
                    .map(|p| Pair {
                        centre: along[col] + p.centre,
                        peak: strongest(&gray, col, p.centre, p.width / 2.0 + 0.5, 1.0),
                        strength: (p.strength / threshold * s.floor).min(20.0),
                        ..p
                    })
                    .collect();
                (!pairs.is_empty()).then_some((col, pairs))
            })
            .collect()
    }
}

/// One pair per column: strong, and near the way the strip was taken along.
fn nearest(columns: &Columns, along: &[f64]) -> Vec<(usize, Pair)> {
    columns
        .iter()
        .map(|(col, pairs)| {
            let score = |p: &Pair| p.strength - (p.centre - along[*col]).abs();
            (*col, *best_by(pairs, score))
        })
        .collect()
}

/// The line on a surface of any shape: each column's pair nearest the path,
/// where enough neighbours continue it.
fn follow(columns: &Columns, path: &[f64], s: &Settings) -> Vec<Chosen> {
    let mut chosen: Vec<Chosen> = nearest(columns, path)
        .into_iter()
        .map(|(col, pair)| Chosen {
            col,
            pair,
            aside: pair.centre,
            kind: Kind::OffCourse,
        })
        .collect();
    for run in runs(&mut chosen, s) {
        if run.len() >= s.min_run {
            for found in run {
                let saturated = found.pair.peak >= s.saturated;
                found.kind = if saturated { Kind::Glare } else { Kind::Line };
            }
        }
    }
    chosen
}

fn offsets() -> Vec<f64> {
    let count = (2.0 * REACH / FINE) as usize + 1;
    (0..count).map(|i| i as f64 * FINE - REACH).collect()
}

/// The first of the items with the highest score.
fn best_by<T>(items: &[T], score: impl Fn(&T) -> f64) -> &T {
    let mut best = &items[0];
    let mut highest = score(best);
    for item in &items[1..] {
        let value = score(item);
        if value > highest {
            (best, highest) = (item, value);
        }
    }
    best
}

/// Opposite edges of one averaged column: a rise and a fall within the
/// admissible widths, both stronger than `threshold`; `strength` is the
/// weaker edge as it is.
fn pairs_of(edge: &[f64], offsets: &[f64], threshold: f64, s: &Settings) -> Vec<Pair> {
    let peaks = |sign: f64| -> Vec<(usize, f64)> {
        (1..edge.len() - 1)
            .filter(|i| {
                let (before, here, after) =
                    (sign * edge[i - 1], sign * edge[*i], sign * edge[i + 1]);
                here > before && here >= after && here > threshold
            })
            .map(|i| {
                let bend = edge[i - 1] - 2.0 * edge[i] + edge[i + 1];
                (
                    i,
                    offsets[i] + FINE * 0.5 * (edge[i - 1] - edge[i + 1]) / bend,
                )
            })
            .collect()
    };
    let falls = peaks(-1.0);
    let mut pairs = Vec::new();
    for (i, left) in peaks(1.0) {
        for (j, right) in &falls {
            let width = right - left;
            if *j > i && (s.width[0]..=s.width[1]).contains(&width) {
                let pair = Pair {
                    centre: (left + right) / 2.0,
                    width,
                    strength: edge[i].min(-edge[*j]),
                    peak: 0.0,
                };
                pairs.push((i, *j, pair));
            }
        }
    }
    // A line's edge and that of a faint reflection beside it are no pair: a
    // pair at least as strong lies between them.
    let holds_a_stronger = |(i, j, pair): &(usize, usize, Pair)| {
        pairs.iter().any(|(from, to, inner)| {
            from >= i && to <= j && (from, to) != (i, j) && inner.strength >= pair.strength
        })
    };
    pairs
        .iter()
        .filter(|pair| !holds_a_stronger(pair))
        .map(|(_, _, pair)| *pair)
        .collect()
}

/// The columns split where the line jumps or is interrupted.
fn runs<'a>(chosen: &'a mut [Chosen], s: &Settings) -> impl Iterator<Item = &'a mut [Chosen]> {
    let max_step = s.max_step;
    chosen.chunk_by_mut(move |a, b| b.col - a.col <= 3 && (b.aside - a.aside).abs() <= max_step)
}

/// Marks the runs that lie on the smooth course as the line.
fn mark_the_line(chosen: &mut [Chosen], s: &Settings) {
    for run in runs(chosen, s) {
        let on_course = run.iter().filter(|c| c.aside.abs() < s.on_course).count();
        if on_course >= s.min_run {
            run.iter_mut().for_each(|c| c.kind = Kind::Line);
        }
    }
}

#[cfg(test)]
mod tests;
