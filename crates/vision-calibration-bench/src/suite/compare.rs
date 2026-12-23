//! Other libraries' results on the suite, against calibration-rs's.
//!
//! A tool's result for entry `id` is `results/<id>/<tool>.json`, written by
//! its harness (`tools/compare/<tool>/`): the parameters it estimated under
//! the labels calibration-rs's covariance uses, the poses under their export
//! names, the standard deviations it reports, and its mean reprojection
//! error. Each comparison measures the difference from the calibration-rs
//! reference in units of the reference's σ, sets the two libraries' σ side
//! by side, and for a synthetic entry measures both against the truth.
//!
//! `results/<id>/<tool>.sha256` (`sha256sum` format) names the observation
//! file the tool's result was computed from. When the entry's observations
//! were frozen again since, or the file is missing, the two results are not
//! of the same data: [`Comparison::same_observations`] is false.

use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use vision_calibration_core::{Iso3, ParameterCovariance, Uncertainty};

use super::manifest::{parse_checksums, sha256_hex};
use super::significance::{
    ParameterChange, export_uncertainty, pose_coordinate, right_perturbation,
};
use super::truth::{Truth, truth_errors};
use super::{ReferenceResult, Suite, SuiteEntry, load_truth};
use crate::stats::median;

/// A result another library produced for a suite entry.
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExternalResult {
    /// Library and version, e.g. `opencv 4.12.0`.
    pub producer: String,
    /// The functions and flags that produced it.
    pub method: String,
    /// Scalar parameters by calibration-rs label.
    pub parameters: BTreeMap<String, f64>,
    /// Poses by calibration-rs export name.
    #[cfg_attr(
        feature = "schema",
        schemars(with = "BTreeMap<String, vision_calibration_core::Iso3Schema>")
    )]
    pub poses: BTreeMap<String, Iso3>,
    /// The library's own standard deviations, by label.
    #[serde(default)]
    pub sigma: BTreeMap<String, f64>,
    /// Mean Euclidean reprojection error, pixels, when the library's
    /// procedure yields one comparable with calibration-rs's.
    #[serde(default)]
    pub mean_reproj_error: Option<f64>,
}

impl ExternalResult {
    fn values(&self) -> Truth {
        Truth {
            parameters: self.parameters.clone(),
            poses: self.poses.clone(),
        }
    }
}

/// One entry, one external tool.
#[derive(Debug, Clone)]
pub struct Comparison {
    /// Entry id.
    pub id: String,
    /// The external tool: the stem of its result file, e.g. `opencv`.
    pub tool: String,
    /// The calibration-rs result compared with.
    pub reference: ReferenceResult,
    /// Whether the external result was computed from the observations the
    /// suite holds now, which the reference was calibrated from.
    pub same_observations: bool,
    /// The external result.
    pub external: ExternalResult,
    /// External value minus calibration-rs's, per label both estimate, in
    /// units of calibration-rs's σ.
    pub differences: Vec<ParameterChange>,
    /// calibration-rs's σ over the external tool's, per label both report.
    pub sigma_ratios: Vec<(String, f64)>,
    /// calibration-rs's mean reprojection error, pixels.
    pub mean_reproj_error: Option<f64>,
    /// For a synthetic entry, both results' errors against the truth.
    pub truth: Option<TruthComparison>,
}

/// Two results' errors against a synthetic entry's truth, per label
/// calibration-rs estimates, both with calibration-rs's σ.
#[derive(Debug, Clone)]
pub struct TruthComparison {
    /// calibration-rs's errors.
    pub ours: Vec<ParameterChange>,
    /// The external result's errors.
    pub theirs: Vec<ParameterChange>,
}

/// Compare every external result stored for `entry` with its reference.
///
/// # Errors
///
/// Fails on an unreadable reference, external result or truth.
pub fn compare_entry(suite: &Suite, entry: &SuiteEntry) -> Result<Vec<Comparison>> {
    let reference_path = suite.reference_path(&entry.id);
    let Some(dir) = reference_path.parent() else {
        return Ok(Vec::new());
    };
    let mut externals: Vec<_> = match std::fs::read_dir(dir) {
        Ok(read) => read
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "json") && p.as_path() != reference_path)
            .collect(),
        Err(_) => return Ok(Vec::new()),
    };
    externals.sort();
    if externals.is_empty() {
        return Ok(Vec::new());
    }
    let reference: ReferenceResult = read_json(&reference_path)?;
    let export = &reference.export;
    let cov = covariance(export)?;
    let observations = Suite::observations_rel(&entry.id);
    let digest = sha256_hex(&suite.read_verified_observations(&entry.id)?);
    let truth = match entry.synthetic {
        Some(_) => Some(load_truth(suite, &entry.id)?),
        None => None,
    };
    externals
        .iter()
        .map(|path| {
            let external: ExternalResult = read_json(path)?;
            let source = path.with_extension("sha256");
            let same_observations = match std::fs::read_to_string(&source) {
                Ok(text) => {
                    parse_checksums(&text)
                        .with_context(|| format!("parse {}", source.display()))?
                        .get(&observations)
                        == Some(&digest)
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
                Err(err) => {
                    return Err(err).with_context(|| format!("read {}", source.display()));
                }
            };
            let values = external.values();
            // `truth_errors` measures the export against a set of values:
            // reference minus external, so negate for external minus ours.
            let differences = truth_errors(export, &values)
                .with_context(|| format!("compare {}", path.display()))?
                .into_iter()
                .map(|c| ParameterChange {
                    delta: -c.delta,
                    ..c
                })
                .collect();
            let sigma_ratios = external
                .sigma
                .iter()
                .filter_map(|(label, theirs)| {
                    let ours = cov.as_ref()?.std_dev(label)?;
                    Some((label.clone(), ours / theirs))
                })
                .collect();
            let truth = match (&truth, &cov) {
                (Some(truth), Some(cov)) => Some(TruthComparison {
                    ours: truth_errors(export, truth)?,
                    theirs: against(&values, truth, cov),
                }),
                _ => None,
            };
            Ok(Comparison {
                id: entry.id.clone(),
                tool: path
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                reference: reference.clone(),
                same_observations,
                external,
                differences,
                sigma_ratios,
                mean_reproj_error: export.get("mean_reproj_error").and_then(Value::as_f64),
                truth,
            })
        })
        .collect()
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))
}

fn covariance(export: &Value) -> Result<Option<ParameterCovariance>> {
    let Some(value) = export_uncertainty(export) else {
        return Ok(None);
    };
    let uncertainty: Uncertainty = serde_json::from_value(value.clone())?;
    Ok(uncertainty.covariance().cloned())
}

/// `values` against `truth` over the labels of `cov` both name, in units of
/// `cov`'s σ.
fn against(values: &Truth, truth: &Truth, cov: &ParameterCovariance) -> Vec<ParameterChange> {
    cov.labels
        .iter()
        .enumerate()
        .filter_map(|(i, label)| {
            let delta = match (values.parameters.get(label), truth.parameters.get(label)) {
                (Some(v), Some(t)) => v - t,
                _ => {
                    let (name, index) = pose_coordinate(label)?;
                    right_perturbation(truth.poses.get(name)?, values.poses.get(name)?)[index]
                }
            };
            Some(ParameterChange {
                label: label.clone(),
                delta,
                sigma: cov.covariance[i][i].max(0.0).sqrt(),
            })
        })
        .collect()
}

fn largest(changes: &[ParameterChange]) -> f64 {
    changes.iter().map(|c| c.z().abs()).fold(0.0, f64::max)
}

/// A Markdown table of the comparisons, with a note under it naming the
/// ones that are not of the same observations.
pub fn render_markdown(comparisons: &[Comparison]) -> String {
    let mut out = String::from(
        "| Entry | Library | Parameters | Largest difference | Median | σ ratio (ours / theirs) | Mean reprojection (ours / theirs) | Truth (ours / theirs) |\n\
         |---|---|---|---|---|---|---|---|\n",
    );
    for c in comparisons {
        let mut z: Vec<f64> = c.differences.iter().map(|d| d.z().abs()).collect();
        let worst = c
            .differences
            .iter()
            .max_by(|a, b| a.z().abs().total_cmp(&b.z().abs()));
        let largest_difference = worst.map_or("—".to_string(), |d| {
            format!("{:.2}σ (`{}`)", d.z().abs(), d.label)
        });
        let ratios: Vec<f64> = c.sigma_ratios.iter().map(|(_, r)| *r).collect();
        let ratio = match (
            ratios.iter().copied().reduce(f64::min),
            ratios.iter().copied().reduce(f64::max),
        ) {
            (Some(lo), Some(hi)) => format!("{lo:.3}–{hi:.3}"),
            _ => "—".to_string(),
        };
        let reproj = match (c.mean_reproj_error, c.external.mean_reproj_error) {
            (Some(ours), Some(theirs)) => format!("{ours:.4} / {theirs:.4} px"),
            _ => "—".to_string(),
        };
        let truth = c.truth.as_ref().map_or("—".to_string(), |t| {
            format!("{:.2}σ / {:.2}σ", largest(&t.ours), largest(&t.theirs))
        });
        out.push_str(&format!(
            "| `{}`{} | {} | {} | {largest_difference} | {} | {ratio} | {reproj} | {truth} |\n",
            c.id,
            if c.same_observations { "" } else { " (*)" },
            c.external.producer,
            z.len(),
            median(&mut z).map_or("—".to_string(), |m| format!("{m:.2}σ")),
        ));
    }
    if comparisons.iter().any(|c| !c.same_observations) {
        out.push_str(
            "\n(*) Not the same corners: the library's result was computed from other \
             observations than the suite holds now. Run its harness again.\n",
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cov(labels: &[&str], var: f64) -> ParameterCovariance {
        let n = labels.len();
        ParameterCovariance::new(
            labels.iter().map(|l| l.to_string()).collect(),
            (0..n)
                .map(|i| (0..n).map(|j| if i == j { var } else { 0.0 }).collect())
                .collect(),
            Vec::new(),
            10,
            5,
        )
    }

    #[test]
    fn values_are_measured_against_the_truth_in_sigma() {
        let truth = Truth {
            parameters: BTreeMap::from([("fx".into(), 1000.0)]),
            poses: BTreeMap::from([("handeye".into(), Iso3::identity())]),
        };
        let mut moved = Iso3::identity();
        moved.translation.vector.x = 0.003;
        let values = Truth {
            parameters: BTreeMap::from([("fx".into(), 1002.0)]),
            poses: BTreeMap::from([("handeye".into(), moved)]),
        };
        let changes = against(&values, &truth, &cov(&["fx", "handeye.tx", "cx"], 1.0));
        assert_eq!(changes.len(), 2);
        assert_eq!(changes[0].z(), 2.0);
        assert!((changes[1].z() - 0.003).abs() < 1e-12);
    }
}
