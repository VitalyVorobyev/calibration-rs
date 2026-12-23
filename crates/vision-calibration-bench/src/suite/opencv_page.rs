//! The performance page's comparison with OpenCV.
//!
//! [`opencv_page`] reads the stored results, `results/<id>/opencv.json`
//! (written by `tools/compare/opencv/compare.py`) and
//! `results/<id>/calibration-rs.json`, and lays out every parameter both
//! estimate. Nothing is calibrated or timed, so the file is written on any
//! machine and follows from committed files alone.
//!
//! An entry is left out, with the reason, when OpenCV has no result for it
//! or when that result was computed from other observations than the suite
//! holds now ([`Comparison::same_observations`]).

use std::collections::BTreeMap;

use anyhow::{Context, Result};
use serde::Serialize;
use serde_json::Value;

use super::compare::{Comparison, compare_entry};
use super::pages::unit_of;
use super::significance::{ParameterChange, Resolver, pose_coordinate};
use super::{Suite, SuiteEntry, load_observations};

/// The comparison's data: `opencv.json` of the page.
#[derive(Debug, Clone, Serialize)]
pub struct OpencvPage {
    /// The suite version.
    pub suite_version: String,
    /// The entries compared, in suite order.
    pub entries: Vec<OpencvEntry>,
    /// The entries left out.
    pub left_out: Vec<LeftOut>,
}

/// One value of each library.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Pair {
    /// calibration-rs's.
    pub ours: f64,
    /// OpenCV's.
    pub opencv: f64,
}

/// One entry calibrated by both libraries from the same observations.
#[derive(Debug, Clone, Serialize)]
pub struct OpencvEntry {
    /// Entry id.
    pub id: String,
    /// Entry description.
    pub description: String,
    /// Problem type.
    pub problem: String,
    /// The calibration-rs version that wrote its result.
    pub ours: String,
    /// The OpenCV version that wrote its result.
    pub opencv: String,
    /// The OpenCV functions and flags.
    pub method: String,
    /// Mean Euclidean reprojection error, pixels, when both are of the same
    /// model. `None` where OpenCV's procedure gives none, and where
    /// calibration-rs's goes through robot poses it corrected and OpenCV's
    /// through the measured ones.
    pub mean_reproj_px: Option<Pair>,
    /// The factor calibration-rs's σ carries for the scatter of the views,
    /// when it applied one.
    pub view_scatter_factor: Option<f64>,
    /// Every parameter both estimate.
    pub parameters: Vec<OpencvParameter>,
}

/// One parameter both libraries estimate.
#[derive(Debug, Clone, Serialize)]
pub struct OpencvParameter {
    /// The covariance label.
    pub label: String,
    /// The unit of every value but `difference_sigma`: `px`, `mm`, `mrad`,
    /// `squares` or empty.
    pub unit: &'static str,
    /// The estimates. `None` for a rotation, which has no value per axis.
    pub value: Option<Pair>,
    /// OpenCV's estimate minus calibration-rs's (a pose's right
    /// perturbation, so in the axes of the frame it maps from).
    pub difference: f64,
    /// `difference` in units of calibration-rs's σ.
    pub difference_sigma: f64,
    /// calibration-rs's stated σ.
    pub sigma: f64,
    /// OpenCV's stated σ, where it reports one.
    pub sigma_opencv: Option<f64>,
    /// Each estimate minus the truth, for a synthetic entry.
    pub truth_error: Option<Pair>,
}

/// An entry the comparison leaves out.
#[derive(Debug, Clone, Serialize)]
pub struct LeftOut {
    /// Entry id.
    pub id: String,
    /// Problem type.
    pub problem: String,
    /// Why.
    pub reason: LeftOutReason,
}

/// Why an entry is not compared.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LeftOutReason {
    /// There is no OpenCV result: it has no method for the problem.
    NoOpencvResult,
    /// OpenCV's stored result is of other observations than the suite holds
    /// now.
    OtherObservations,
}

impl OpencvPage {
    /// The file's text.
    ///
    /// # Errors
    ///
    /// Fails when a value cannot be written as JSON.
    pub fn to_json(&self) -> Result<String> {
        let mut text = serde_json::to_string_pretty(self)?;
        text.push('\n');
        Ok(text)
    }
}

/// Lay out the stored OpenCV results of the whole suite.
///
/// # Errors
///
/// Fails on an unreadable observation file, reference, OpenCV result or
/// truth.
pub fn opencv_page(suite: &Suite) -> Result<OpencvPage> {
    let mut page = OpencvPage {
        suite_version: suite.manifest.suite_version.clone(),
        entries: Vec::new(),
        left_out: Vec::new(),
    };
    for entry in &suite.manifest.entries {
        let comparison = compare_entry(suite, entry)
            .with_context(|| format!("compare {}", entry.id))?
            .into_iter()
            .find(|c| c.tool == "opencv");
        let problem = load_observations(suite, &entry.id)?.input.problem_name();
        let reason = match &comparison {
            None => LeftOutReason::NoOpencvResult,
            Some(c) if !c.same_observations => LeftOutReason::OtherObservations,
            Some(c) => {
                page.entries.push(
                    opencv_entry(entry, problem, c)
                        .with_context(|| format!("compare {}", entry.id))?,
                );
                continue;
            }
        };
        page.left_out.push(LeftOut {
            id: entry.id.clone(),
            problem: problem.to_string(),
            reason,
        });
    }
    Ok(page)
}

fn opencv_entry(entry: &SuiteEntry, problem: &str, c: &Comparison) -> Result<OpencvEntry> {
    let export = &c.reference.export;
    let result = Resolver::new(export)?;
    // A board declared with squares of 1 has no published size, so its
    // lengths are in squares, not metres.
    let in_squares = entry
        .measure_board
        .as_ref()
        .is_some_and(|m| m.square_size_m == 1.0);
    let errors = |changes: &[ParameterChange]| -> BTreeMap<String, f64> {
        changes.iter().map(|c| (c.label.clone(), c.delta)).collect()
    };
    let truth = c
        .truth
        .as_ref()
        .map(|t| (errors(&t.ours), errors(&t.theirs)));
    let parameters = c
        .differences
        .iter()
        .map(|d| {
            let (unit, scale) = match unit_of(&d.label) {
                ("mm", _) if in_squares => ("squares", 1.0),
                other => other,
            };
            let value = match pose_coordinate(&d.label) {
                None => Some((
                    result.scalar(&d.label, None)?,
                    *c.external
                        .parameters
                        .get(&d.label)
                        .with_context(|| format!("no OpenCV value of {}", d.label))?,
                )),
                Some((_, ..3)) => None,
                Some((name, axis)) => Some((
                    result.pose(name, None)?.translation.vector[axis - 3],
                    c.external
                        .poses
                        .get(name)
                        .with_context(|| format!("no OpenCV pose {name}"))?
                        .translation
                        .vector[axis - 3],
                )),
            };
            let pair = |(ours, opencv): (f64, f64)| Pair {
                ours: ours * scale,
                opencv: opencv * scale,
            };
            Ok(OpencvParameter {
                label: d.label.clone(),
                unit,
                value: value.map(pair),
                difference: d.delta * scale,
                difference_sigma: d.z(),
                sigma: d.sigma * scale,
                sigma_opencv: c.external.sigma.get(&d.label).map(|s| s * scale),
                truth_error: truth.as_ref().and_then(|(ours, theirs)| {
                    Some(pair((*ours.get(&d.label)?, *theirs.get(&d.label)?)))
                }),
            })
        })
        .collect::<Result<_>>()?;
    let corrects_robot = export
        .get("robot_refinement")
        .is_some_and(|refinement| !refinement.is_null());
    Ok(OpencvEntry {
        id: entry.id.clone(),
        description: entry.description.clone(),
        problem: problem.to_string(),
        ours: c.reference.producer.clone(),
        opencv: c.external.producer.clone(),
        method: c.external.method.clone(),
        mean_reproj_px: match (c.mean_reproj_error, c.external.mean_reproj_error) {
            (Some(ours), Some(opencv)) if !corrects_robot => Some(Pair { ours, opencv }),
            _ => None,
        },
        view_scatter_factor: export
            .pointer("/uncertainty/view_scatter")
            .and_then(Value::as_f64)
            .map(f64::sqrt),
        parameters,
    })
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::*;
    use crate::suite::{Tolerance, drifts};

    fn repo() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn suite() -> Suite {
        Suite::load(&repo().join("regression/suite.toml")).unwrap()
    }

    /// The committed page data is what the committed results say: a new
    /// reference or OpenCV result needs `suite pages-perf --opencv-only`.
    #[test]
    fn the_committed_page_follows_from_the_committed_results() {
        let path = repo().join(".github/pages/performance/opencv.json");
        let committed: Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let page = serde_json::to_value(opencv_page(&suite()).unwrap()).unwrap();
        let found = drifts(&page, &committed, Tolerance::default());
        assert!(
            found.is_empty(),
            "run `calib-bench suite pages-perf --opencv-only --out \
             .github/pages/performance/data.json`: {found:#?}"
        );
    }

    #[test]
    fn a_result_of_other_observations_is_left_out() {
        let dir = std::env::temp_dir().join(format!("opencv_page_{}", std::process::id()));
        let id = "synth_planar";
        let results = dir.join("results").join(id);
        for sub in ["observations", "truth", "results/synth_planar"] {
            std::fs::create_dir_all(dir.join(sub)).unwrap();
        }
        let source = suite();
        let copy = |rel: &str| {
            std::fs::copy(source.root.join(rel), dir.join(rel)).unwrap();
        };
        copy("SHA256SUMS");
        copy("observations/synth_planar.json");
        copy("truth/synth_planar.json");
        copy("results/synth_planar/calibration-rs.json");
        copy("results/synth_planar/opencv.json");
        copy("results/synth_planar/opencv.sha256");
        let mut small = source.clone();
        small.root = dir.clone();
        small.manifest.entries.retain(|e| e.id == id);

        let page = opencv_page(&small).unwrap();
        assert_eq!(page.entries.len(), 1);
        let fx = &page.entries[0].parameters[0];
        let (value, error) = (fx.value.unwrap(), fx.truth_error.unwrap());
        assert_eq!(fx.label, "fx");
        assert!((value.opencv - value.ours - fx.difference).abs() < 1e-9);
        assert!((error.opencv - error.ours - fx.difference).abs() < 1e-9);

        let reason = |suite: &Suite| opencv_page(suite).unwrap().left_out[0].reason;
        let sidecar = results.join("opencv.sha256");
        let other = format!("{}  observations/{id}.json\n", "0".repeat(64));
        std::fs::write(&sidecar, other).unwrap();
        assert_eq!(reason(&small), LeftOutReason::OtherObservations);
        std::fs::remove_file(&sidecar).unwrap();
        assert_eq!(reason(&small), LeftOutReason::OtherObservations);
        std::fs::remove_file(results.join("opencv.json")).unwrap();
        assert_eq!(reason(&small), LeftOutReason::NoOpencvResult);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
