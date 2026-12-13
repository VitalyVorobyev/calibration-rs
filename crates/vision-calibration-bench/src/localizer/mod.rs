//! The corner-localizer study (`calib-bench diagnose localizer`): how the
//! corner localizers compare on real images, without a truth for corner
//! positions.
//!
//! Each entry is detected once per localizer (through the detection cache,
//! so a rerun reads its features back), then judged on its own features and
//! on the corners every localizer found:
//!
//! * noise and consistency: the residual of held-out views after each
//!   camera's pose (or a rig's one pose) is refitted to the view's corners,
//!   a rig's epipolar distance and triangulated board lengths (RMS);
//! * bias-sensitive: the signed epipolar offset and board-length error with
//!   view-clustered standard errors, the corners' pixel locking, the
//!   split-half scatter of the intrinsics, the extrinsics and the hand-eye;
//! * prediction: a robot dataset's held-out views placed by the robot pose
//!   and the fold's hand-eye with no fit at all, compared per fold
//!   ([`paired`](mod@paired));
//! * where the held-out residual grows: by radius, by the board's
//!   obliquity to the ray, by the projected square size and by measured blur.
//!
//! The study's note (`docs/notes/corner-localizer-study.md`) says what of
//! this harness stays once its question is settled.

pub mod data;
pub mod eval;
pub mod fit;
pub mod geometry;
pub mod lock;
pub mod paired;
pub mod pose;
pub mod report;
pub mod stats;
pub mod synth;
pub mod timing;
pub mod variant;

use std::collections::HashMap;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use vision_calibration_dataset::TargetSpec;

use crate::detect::detection_cache;
use crate::manifest::dataset_spec;
use crate::registry::BenchEntry;
use crate::run::progress_label;
use data::{StudyData, assign_keys, common, detect, point_id};
use eval::{BlurMap, EvalOptions, VariantEval, evaluate};
use fit::FitContext;
use paired::{Paired, paired};
pub use variant::Variant;

/// The study's settings.
#[derive(Debug, Clone)]
pub struct StudyOptions {
    /// The localizers, the first being the reference of the summaries.
    pub variants: Vec<Variant>,
    /// Resampling settings.
    pub eval: EvalOptions,
    /// Also judge every localizer on the corners all of them found.
    pub common: bool,
    /// Measure each corner's blur (one more ChESS pass) to bin the residual.
    pub blur: bool,
}

/// One localizer that produced no result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VariantFailure {
    /// The localizer.
    pub variant: String,
    /// Why.
    pub error: String,
}

/// The study of one entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntryStudy {
    /// The entry id.
    pub id: String,
    /// `chessboard`, `charuco` or `puzzleboard`.
    pub target: String,
    /// The calibration problem.
    pub problem: String,
    /// Cameras.
    pub num_cameras: usize,
    /// Each localizer on its own features.
    pub own: Vec<VariantEval>,
    /// Each localizer on the corners every localizer found.
    pub common: Vec<VariantEval>,
    /// Each localizer against the first, over the same held-out views and
    /// folds: on the common corners where they were judged, else on each
    /// one's own.
    pub paired: Vec<Paired>,
    /// Localizers that failed.
    pub failures: Vec<VariantFailure>,
}

/// The target kinds the study covers, by name.
fn target_name(target: &TargetSpec) -> Option<&'static str> {
    match target {
        TargetSpec::Chessboard { .. } => Some("chessboard"),
        TargetSpec::Charuco { .. } => Some("charuco"),
        TargetSpec::Puzzleboard { .. } => Some("puzzleboard"),
        _ => None,
    }
}

/// Run the study on `entry`.
pub fn study_entry(entry: &BenchEntry, opts: &StudyOptions) -> Result<EntryStudy> {
    let spec = dataset_spec(entry)?;
    let target = target_name(&spec.target)
        .with_context(|| format!("entry `{}`: not a chess-corner target", entry.id))?;
    let ctx = FitContext::new(entry, &spec)?;
    let cache = detection_cache();
    let mut failures = Vec::new();
    let mut names = Vec::new();
    let mut datasets = Vec::new();
    for &variant in &opts.variants {
        progress_label(&entry.id, format!("detecting with {variant}"));
        let mut s = spec.clone();
        variant.apply(&mut s)?;
        match detect(&s, &entry.data_root, entry.problem, &cache) {
            Ok(d) => {
                names.push(variant.to_string());
                datasets.push(d);
            }
            Err(e) => failures.push(VariantFailure {
                variant: variant.to_string(),
                error: format!("detection: {e:#}"),
            }),
        }
    }
    let with_blur = opts.blur && target != "charuco";
    if with_blur {
        progress_label(&entry.id, "measuring blur (chess)");
        let mut s = spec.clone();
        Variant::Chess.apply(&mut s)?;
        if let Some(d) = s.detector.as_mut() {
            d.measure_blur = Some(true);
        }
        datasets.push(detect(&s, &entry.data_root, entry.problem, &cache)?);
    }
    assign_keys(&mut datasets);
    let blur: Option<BlurMap> = with_blur.then(|| {
        let measured = datasets.pop().expect("the blur pass was pushed last");
        let mut map = HashMap::new();
        for view in &measured.views {
            for (c, obs) in view.cameras.iter().enumerate() {
                let Some(obs) = obs else { continue };
                for i in 0..obs.len() {
                    if let Some(b) = obs.blur(i) {
                        map.insert((view.key, c, point_id(obs, i)), b.sigma_px());
                    }
                }
            }
        }
        map
    });

    let mut run_named = |label: &str, names: &[String], sets: &[StudyData]| -> Vec<VariantEval> {
        let mut out = Vec::new();
        for (name, data) in names.iter().zip(sets) {
            progress_label(&entry.id, format!("evaluating {name} ({label})"));
            match evaluate(&ctx, name.clone(), data, blur.as_ref(), opts.eval) {
                Ok(e) => out.push(e),
                Err(e) => failures.push(VariantFailure {
                    variant: format!("{name} ({label})"),
                    error: format!("{e:#}"),
                }),
            }
        }
        out
    };
    let own = run_named("own", &names.clone(), &datasets);
    // A localizer whose every corner is common keeps its own result.
    let common_evals = if opts.common && datasets.len() > 1 {
        let shared = common(&datasets, 8)?;
        let (same, differ): (Vec<_>, Vec<_>) = (0..shared.len()).partition(|&i| {
            shared[i].feature_count() == datasets[i].feature_count()
                && shared[i].views.len() == datasets[i].views.len()
        });
        let differing: Vec<StudyData> = differ.iter().map(|&i| shared[i].clone()).collect();
        let differing_names: Vec<String> = differ.iter().map(|&i| names[i].clone()).collect();
        let mut evals = run_named("common", &differing_names, &differing);
        evals.extend(
            same.iter()
                .filter_map(|&i| own.iter().find(|e| e.variant == names[i]).cloned()),
        );
        evals.sort_by_key(|e| names.iter().position(|n| *n == e.variant));
        evals
    } else {
        Vec::new()
    };
    let (compared, corners) = if common_evals.is_empty() {
        (&own, "own")
    } else {
        (&common_evals, "common")
    };
    let paired = match compared.split_first() {
        Some((reference, rest)) => rest
            .iter()
            .map(|e| paired(reference, e, corners, opts.eval.seed))
            .collect(),
        None => Vec::new(),
    };
    Ok(EntryStudy {
        id: entry.id.clone(),
        target: target.to_owned(),
        problem: format!("{:?}", entry.problem),
        num_cameras: datasets.first().map_or(0, |d| d.num_cameras),
        own,
        common: common_evals,
        paired,
        failures,
    })
}
