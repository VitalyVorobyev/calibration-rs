//! The best smooth way of a bright stripe through the columns.

use super::filters::Grid;

/// Columns between two steps of the search.
const STRIDE: usize = 4;
/// What a step of one row costs, in units of the noise.
const STEP_COST: f64 = 0.35;
/// What a jump of any height costs where jumps are allowed: two steps along a
/// line that is clearly there.
const JUMP_COST: f64 = 12.0;
/// Half the columns the path is smoothed over.
const SMOOTH: usize = 12;

/// A row for every column, from the edge response `near`: the path with the
/// strongest pairs of opposite edges 2 to 7 rows apart that moves at most two
/// rows in four columns. Beyond "clearly there" strength buys nothing, so a
/// bright spot does not draw the path from a dim line. With `jumps` it may
/// also leap to any row, for a line that breaks off at an object's edge.
pub(super) fn smooth_path(near: &Grid, noise: f64, jumps: bool) -> Vec<f64> {
    let rows = near.rows();
    let score = |col: usize| -> Vec<f64> {
        let mut score = vec![f64::NEG_INFINITY; rows];
        for gap in 2..8usize {
            for top in 0..rows.saturating_sub(gap) {
                let pair = near.at(top, col).min(-near.at(top + gap, col));
                let middle = &mut score[top + gap / 2];
                *middle = middle.max(pair);
            }
        }
        for value in &mut score {
            *value = (*value / noise).clamp(-1.0, 6.0);
        }
        score
    };
    let knots: Vec<usize> = (0..near.cols()).step_by(STRIDE).collect();
    let mut total = score(knots[0]);
    let mut came_from: Vec<Vec<usize>> = Vec::with_capacity(knots.len());
    for col in &knots[1..] {
        let mut best = vec![f64::NEG_INFINITY; rows];
        let mut from: Vec<usize> = (0..rows).collect();
        for step in [0isize, -1, 1, -2, 2] {
            let cost = STEP_COST * step.unsigned_abs() as f64;
            for row in 0..rows {
                let Some(before) = row.checked_add_signed(-step).filter(|r| *r < rows) else {
                    continue;
                };
                let value = total[before] - cost;
                if value > best[row] {
                    best[row] = value;
                    from[row] = before;
                }
            }
        }
        if jumps {
            let start = first_highest(&total);
            for row in 0..rows {
                if total[start] - JUMP_COST > best[row] {
                    best[row] = total[start] - JUMP_COST;
                    from[row] = start;
                }
            }
        }
        total = best.iter().zip(score(*col)).map(|(b, s)| b + s).collect();
        came_from.push(from);
    }
    let mut row = first_highest(&total);
    let mut at_knots = vec![row];
    for from in came_from.iter().rev() {
        row = from[row];
        at_knots.push(row);
    }
    at_knots.reverse();

    // Between two knots the path is straight; a jump lies halfway.
    let last = at_knots.len() - 1;
    let mut path = Vec::with_capacity(near.cols());
    let mut starts = vec![0];
    for col in 0..near.cols() {
        let knot = (col / STRIDE).min(last);
        let next = (knot + 1).min(last);
        let (here, there) = (at_knots[knot] as f64, at_knots[next] as f64);
        let past = col - knot * STRIDE;
        if (there - here).abs() > 2.0 {
            path.push(if past < STRIDE / 2 { here } else { there });
            if past == STRIDE / 2 {
                starts.push(col);
            }
        } else {
            let part = if next == knot {
                0.0
            } else {
                past as f64 / STRIDE as f64
            };
            path.push(here * (1.0 - part) + there * part);
        }
    }
    starts.push(path.len());
    starts
        .windows(2)
        .flat_map(|ends| smoothed(&path[ends[0]..ends[1]]))
        .collect()
}

fn first_highest(values: &[f64]) -> usize {
    let mut best = 0;
    for (row, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = row;
        }
    }
    best
}

/// The moving mean; past its ends the path goes on point-reflected, so that a
/// straight one stays as it is. A piece too short for that is left alone.
fn smoothed(path: &[f64]) -> Vec<f64> {
    if path.len() <= SMOOTH {
        return path.to_vec();
    }
    let end = path.len() as isize - 1;
    let at = |i: isize| {
        if i < 0 {
            2.0 * path[0] - path[(-i) as usize]
        } else if i > end {
            2.0 * path[end as usize] - path[(2 * end - i) as usize]
        } else {
            path[i as usize]
        }
    };
    let reach = SMOOTH as isize;
    (0..=end)
        .map(|i| (i - reach..=i + reach).map(at).sum::<f64>() / (2 * SMOOTH + 1) as f64)
        .collect()
}
