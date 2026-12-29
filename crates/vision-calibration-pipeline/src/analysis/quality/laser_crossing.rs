//! The check that a rig's laser lines agree where they cross on the target.

use std::collections::{BTreeMap, BTreeSet};

use super::{CheckKind, CheckStatus, QualityCheck, QualityThresholds, Unit};
use crate::Error;
use crate::analysis::laser_snap::SnapModel;
use crate::analysis::{CrossingOptions, LaserCrossing};
use crate::common::CalibratedCameras;

/// The fewest views a pair of lines must cross in for its median to count:
/// with fewer, one bad view decides it.
const MIN_VIEWS: usize = 3;

/// The distance of the laser lines where they cross on the target, judged
/// pair by pair; `None` when neither limit is set.
pub(super) fn laser_crossing<E: CalibratedCameras + ?Sized>(
    export: &E,
    thresholds: &QualityThresholds,
) -> Option<QualityCheck> {
    let limits = Limits::new(thresholds)?;
    Some(
        crossings(export)
            .and_then(|crossings| judge(&crossings, &limits, thresholds.min_mirror_angle_deg))
            .unwrap_or_else(|reason| {
                QualityCheck::not_applicable(CheckKind::LaserCrossing, None, reason)
            }),
    )
}

/// The limits that are set, at least one of them.
struct Limits {
    warn: Option<f64>,
    fail: Option<f64>,
    /// The smaller one.
    lowest: f64,
}

impl Limits {
    fn new(thresholds: &QualityThresholds) -> Option<Self> {
        let (warn, fail) = (
            thresholds.laser_crossing_warn_m,
            thresholds.laser_crossing_fail_m,
        );
        Some(Self {
            warn,
            fail,
            lowest: warn.or(fail)?,
        })
    }

    /// The status of a distance and the limit that decided it.
    fn status(&self, distance: f64) -> (CheckStatus, f64) {
        match (self.fail, self.warn) {
            (Some(fail), _) if distance > fail => (CheckStatus::Fail, fail),
            (_, Some(warn)) if distance > warn => (CheckStatus::Warn, warn),
            _ => (CheckStatus::Pass, self.lowest),
        }
    }
}

/// The crossings of every view on the target, which is flat; or why there
/// are none.
fn crossings<E: CalibratedCameras + ?Sized>(
    export: &E,
) -> Result<Vec<(usize, LaserCrossing)>, String> {
    let scene = export
        .laser_scene()
        .ok_or("the result has no laser lines of several cameras")?;
    let options = CrossingOptions::default();
    let collect = || -> Result<Vec<(usize, LaserCrossing)>, Error> {
        let model = SnapModel::new(&scene)?;
        let mut crossings = Vec::new();
        for view in 0..model.num_views() {
            let snap = model.snap(view, &options)?;
            crossings.extend(snap.crossings.into_iter().map(|c| (view, c)));
        }
        Ok(crossings)
    };
    let crossings = collect().map_err(|e| match e {
        Error::InvalidInput { reason } => reason,
        e => format!("the laser lines could not be measured on the target: {e}"),
    })?;
    if crossings.is_empty() {
        return Err("no two laser lines cross on the target".into());
    }
    Ok(crossings)
}

/// The verdict on `crossings`, each with its view; or why none can be
/// judged.
fn judge(
    crossings: &[(usize, LaserCrossing)],
    limits: &Limits,
    min_mirror_angle_deg: f64,
) -> Result<QualityCheck, String> {
    let mut pairs: BTreeMap<[usize; 2], Vec<f64>> = BTreeMap::new();
    let mut bad_views = BTreeSet::new();
    let mut judged = 0;
    for (view, crossing) in crossings {
        if crossing
            .mirror_angle_deg
            .is_some_and(|angle| angle < min_mirror_angle_deg)
        {
            continue;
        }
        judged += 1;
        let distance = crossing.distance_m.abs();
        pairs.entry(crossing.cameras).or_default().push(distance);
        if limits.fail.is_some_and(|fail| distance > fail) {
            bad_views.insert(*view);
        }
    }
    let near_mirror = crossings.len() - judged;
    if judged == 0 {
        return Err(format!(
            "every one of the {near_mirror} crossings of two laser lines is seen within \
             {min_mirror_angle_deg}° of the laser's mirror reflection, where a line is not reliable"
        ));
    }
    let found = pairs.len();
    let medians: Vec<([usize; 2], f64, usize)> = pairs
        .into_iter()
        .filter(|(_, distances)| distances.len() >= MIN_VIEWS)
        .map(|(pair, mut distances)| (pair, median(&mut distances), distances.len()))
        .collect();
    let Some(&(worst, distance, views)) = medians.iter().max_by(|a, b| a.1.total_cmp(&b.1)) else {
        return Err(format!(
            "no two laser lines cross in {MIN_VIEWS} views or more, too few to judge a pair by"
        ));
    };

    let (status, threshold) = limits.status(distance);
    let mm = |metres: f64| format!("{:.3} mm", metres * 1e3);
    let mut message = format!(
        "where two laser lines cross on the target they are up to {} apart: {}, the median of \
         {views} views; {judged} crossings of {found} pairs judged",
        mm(distance),
        pair_name(worst),
    );
    if near_mirror > 0 {
        message.push_str(&format!(
            ", {near_mirror} left out within {min_mirror_angle_deg}° of the laser's mirror \
             reflection"
        ));
    }
    let rare = found - medians.len();
    if rare > 0 {
        message.push_str(&format!(
            "; {rare} of the pairs cross in fewer than {MIN_VIEWS} views and do not count"
        ));
    }
    if let (Some(fail), false) = (limits.fail, bad_views.is_empty()) {
        message.push_str(&format!(
            "; views with a crossing above {}: {}",
            mm(fail),
            bad_views.len()
        ));
    }
    let subjects = medians
        .iter()
        .filter(|(_, distance, _)| *distance > limits.lowest)
        .map(|(pair, ..)| pair_name(*pair))
        .chain(bad_views.iter().map(|view| format!("view {view}")))
        .collect();
    Ok(
        QualityCheck::new(CheckKind::LaserCrossing, None, status, message)
            .measured(distance, threshold, Unit::Metre)
            .naming(subjects),
    )
}

fn pair_name([a, b]: [usize; 2]) -> String {
    format!("cam{a}/cam{b}")
}

/// The median of `values`, which is not empty.
fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let half = values.len() / 2;
    if values.len() % 2 == 1 {
        values[half]
    } else {
        0.5 * (values[half - 1] + values[half])
    }
}

#[cfg(test)]
mod tests;
