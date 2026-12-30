//! A solve's covariance in the public terms of [`Uncertainty`]: parameter
//! labels instead of IR blocks and coordinates, shared parameters apart
//! from per-view ones.

use std::collections::BTreeMap;

use nalgebra::DMatrix;
use vision_calibration_core::{
    CombinationTerm, GroupScatter, Iso3, NoiseLevel, ParameterCovariance, ResidualNoise,
    SecondOrderError, Uncertainty, UncertaintyUnavailable, ViewCovariance,
};

use crate::backend::BackendSolution;
use crate::backend::covariance::{
    Coordinate, FamilyNoise, ParamUncertainty, SecondOrder, UnavailableReason,
};
use crate::ir::{CameraModelSpec, HandeyeMode, ManifoldKind, ParamBlock, ProblemIR};
use crate::params::blur_shift::BLUR_SHIFT_BLOCK;
use crate::params::camera::camera_block_labels;
use crate::params::cover::COVER_BLOCK;
use crate::params::laser_plane::{PLANE_BEND_BLOCK, PLANE_SHAPE_BLOCK};
use crate::params::pose_se3::se3_dvec_to_iso3;

/// How one IR block's coordinates are named.
pub(crate) struct BlockLabels {
    /// The view the block belongs to; `None` for a shared block.
    pub view: Option<usize>,
    /// The block's name in labels, e.g. `cam_se3_target`.
    pub name: String,
    /// One label per reported coordinate (a Euclidean block's components, an
    /// SE3 block's `[rx, ry, rz, tx, ty, tz]`, an S² block's `[nx, ny, nz]`).
    /// Per-view labels omit the view, which [`ViewCovariance::view`] carries.
    pub coordinates: Vec<String>,
    /// For an SE3 block reported as the inverse of the pose it stores: the
    /// stored pose at the solution.
    pub inverse_of: Option<Iso3>,
    /// A block the problem fixes by construction, such as the identity
    /// camera-to-rig pose of a single-camera problem; it is not listed among
    /// the fixed parameters.
    pub internal: bool,
}

impl BlockLabels {
    /// A shared block whose coordinates have the given labels.
    pub(crate) fn shared(name: &str, coordinates: &[&str]) -> Self {
        Self::shared_owned(
            name.to_string(),
            coordinates.iter().map(|c| c.to_string()).collect(),
        )
    }

    /// [`Self::shared`] from owned labels.
    pub(crate) fn shared_owned(name: String, coordinates: Vec<String>) -> Self {
        Self {
            view: None,
            name,
            coordinates,
            inverse_of: None,
            internal: false,
        }
    }

    /// A shared SE3 pose, labelled `<name>.rx … <name>.tz`.
    pub(crate) fn shared_pose(name: &str) -> Self {
        Self {
            view: None,
            name: name.to_string(),
            coordinates: pose_labels(name),
            inverse_of: None,
            internal: false,
        }
    }

    /// A per-view SE3 pose, labelled `<name>.rx … <name>.tz`.
    pub(crate) fn view_pose(view: usize, name: &str) -> Self {
        Self {
            view: Some(view),
            ..Self::shared_pose(name)
        }
    }

    /// Report this SE3 block as the inverse of the stored pose `stored`.
    fn inverted(self, stored: Iso3) -> Self {
        Self {
            inverse_of: Some(stored),
            ..self
        }
    }

    fn internal(self) -> Self {
        Self {
            internal: true,
            ..self
        }
    }
}

/// `<name>.rx, <name>.ry, <name>.rz, <name>.tx, <name>.ty, <name>.tz`.
pub(crate) fn pose_labels(name: &str) -> Vec<String> {
    ["rx", "ry", "rz", "tx", "ty", "tz"]
        .iter()
        .map(|c| format!("{name}.{c}"))
        .collect()
}

/// The labelled first-order covariance at the last iterate of a solve that
/// stopped on its iteration budget ([`BackendSolution::last_iterate`]): a
/// diagnostic of which parameters the data separates there, not an
/// uncertainty. `None` for a converged solve or one where it was not formed.
pub(crate) fn labelled_last_iterate(
    ir: &ProblemIR,
    solution: &BackendSolution,
    labels: &[BlockLabels],
) -> Option<ParameterCovariance> {
    let estimate = solution.last_iterate.as_ref()?;
    let at_last = ParamUncertainty::Available(estimate.clone());
    match labelled(ir, &at_last, &solution.noise, labels) {
        Uncertainty::Available(covariance) => Some(covariance),
        Uncertainty::Unavailable { .. } => None,
    }
}

/// The labelled uncertainty of a solve of `ir`, with the noise levels of
/// its residual families; `labels` names each IR block (by id).
pub(crate) fn labelled(
    ir: &ProblemIR,
    solve: &ParamUncertainty,
    noise: &[FamilyNoise],
    labels: &[BlockLabels],
) -> Uncertainty {
    debug_assert_eq!(labels.len(), ir.params.len(), "one label set per IR block");
    let label = |c: &Coordinate| coordinate_label(&labels[c.block], c.index);
    let estimate = match solve {
        ParamUncertainty::Available(estimate) => estimate,
        ParamUncertainty::Unavailable(reason) => {
            let reason = match reason {
                UnavailableReason::NotConverged => UncertaintyUnavailable::NotConverged,
                UnavailableReason::NoRedundancy => UncertaintyUnavailable::NoRedundancy,
                UnavailableReason::NotComputed => UncertaintyUnavailable::NotComputed,
                UnavailableReason::RankDeficient { unobservable } => {
                    UncertaintyUnavailable::RankDeficient {
                        unobservable: dedup(unobservable.iter().map(label)),
                    }
                }
                UnavailableReason::AtBound { coordinates } => UncertaintyUnavailable::AtBound {
                    labels: dedup(coordinates.iter().map(label)),
                },
            };
            return Uncertainty::Unavailable { reason };
        }
    };

    let inverses = inverse_map(estimate.matrix.nrows(), &estimate.coordinates, labels);
    let matrix = match &inverses {
        Some(m) => m * &estimate.matrix * m.transpose(),
        None => estimate.matrix.clone(),
    };

    // Matrix positions of the shared coordinates and of each view's.
    let mut shared = Vec::new();
    let mut views: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, c) in estimate.coordinates.iter().enumerate() {
        match labels[c.block].view {
            None => shared.push(i),
            Some(view) => views.entry(view).or_default().push(i),
        }
    }
    let block = |positions: &[usize]| -> Vec<Vec<f64>> {
        positions
            .iter()
            .map(|&a| positions.iter().map(|&b| matrix[(a, b)]).collect())
            .collect()
    };
    let local_label = |i: usize| {
        let c = estimate.coordinates[i];
        labels[c.block].coordinates[c.index].clone()
    };

    let mut covariance = ParameterCovariance::new(
        shared.iter().map(|&i| local_label(i)).collect(),
        block(&shared),
        residual_noise(noise),
        estimate.num_residuals,
        estimate.dof,
    );
    covariance.views = views
        .into_iter()
        .map(|(view, positions)| {
            ViewCovariance::new(
                view,
                positions.iter().map(|&i| local_label(i)).collect(),
                block(&positions),
            )
        })
        .collect();
    covariance.fixed = fixed_labels(ir, labels);
    covariance.view_scatter = estimate.view_scatter;
    covariance.view_scatter_groups = estimate
        .group_scatter
        .iter()
        .map(|scatter| {
            let members = shared
                .iter()
                .filter(|&&i| {
                    let block = estimate.coordinates[i].block;
                    ir.params[block].group() == Some(scatter.group)
                })
                .map(|&i| local_label(i))
                .collect();
            GroupScatter::new(scatter.group, members, scatter.total, scatter.added)
        })
        .collect();
    covariance.variance_factor = estimate.variance_factor;
    covariance.second_order = estimate.second_order.as_ref().and_then(|second| {
        // `δ' = M δ`, so a function `aᵀ δ` is `(M⁻ᵀ a)ᵀ δ'`.
        let coefficients = match &inverses {
            Some(m) => m.clone().try_inverse()?.transpose() * &second.combination,
            None => second.combination.clone(),
        };
        Some(second_order_error(
            second,
            &coefficients,
            &matrix,
            &shared,
            local_label,
        ))
    });
    Uncertainty::Available(covariance)
}

/// A combination's terms are the shared parameters whose weight is at least
/// this share of the largest.
const COMBINATION_SHARE: f64 = 0.25;
/// At most this many terms name a combination.
const COMBINATION_TERMS: usize = 6;

/// The reported form of a second-order prediction: the variance ratios as
/// scatter ratios, and the worst combination's coefficients (over
/// `matrix`'s coordinates) as weights of the shared parameters (`shared`,
/// positions in `matrix`) in units of their σ.
fn second_order_error(
    second: &SecondOrder,
    coefficients: &nalgebra::DVector<f64>,
    matrix: &DMatrix<f64>,
    shared: &[usize],
    label: impl Fn(usize) -> String,
) -> SecondOrderError {
    let mut terms: Vec<(usize, f64)> = shared
        .iter()
        .map(|&i| (i, coefficients[i] * matrix[(i, i)].max(0.0).sqrt()))
        .filter(|t| t.1.is_finite())
        .collect();
    terms.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then(a.0.cmp(&b.0)));
    // The combination's sign is arbitrary: its largest weight is +1.
    let scale = terms.first().map_or(1.0, |t| t.1);
    let combination = if scale != 0.0 {
        terms
            .iter()
            .take(COMBINATION_TERMS)
            .take_while(|t| (t.1 / scale).abs() >= COMBINATION_SHARE)
            .map(|&(i, w)| CombinationTerm::new(label(i), w / scale))
            .collect()
    } else {
        Vec::new()
    };
    SecondOrderError::new(
        second.max_variance_ratio.sqrt(),
        second.mean_variance_ratio,
        combination,
    )
}

/// The noise levels of a solve's residual families, as results report them.
pub(crate) fn residual_noise(noise: &[FamilyNoise]) -> Vec<ResidualNoise> {
    noise
        .iter()
        .map(|f| {
            let level = if f.whitened {
                NoiseLevel::Sigma0(f.sigma)
            } else {
                NoiseLevel::Sigma(f.sigma)
            };
            ResidualNoise::new(f.family.clone(), level, f.num_residuals)
        })
        .collect()
}

/// Labels in first-seen order, without repeats.
fn dedup(labels: impl Iterator<Item = String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for label in labels {
        if !out.contains(&label) {
            out.push(label);
        }
    }
    out
}

/// The map that takes every block flagged [`BlockLabels::inverse_of`] to the
/// tangent of the inverse pose, over a covariance of dimension `dim`;
/// `None` when no block is.
///
/// For `T' = T·Exp(δ)`, `T'⁻¹ = T⁻¹·Exp(−Ad_T δ)`, so the inverse's
/// right-perturbation coordinates are `−Ad_T δ` with, for `δ = [ω, v]`,
/// `Ad_T = [[R, 0], [[t]× R, R]]`.
fn inverse_map(
    dim: usize,
    coordinates: &[Coordinate],
    labels: &[BlockLabels],
) -> Option<DMatrix<f64>> {
    let mut map: Option<DMatrix<f64>> = None;
    for (block, names) in labels.iter().enumerate() {
        let Some(stored) = names.inverse_of else {
            continue;
        };
        let positions: Vec<usize> = (0..coordinates.len())
            .filter(|&i| coordinates[i].block == block)
            .collect();
        if positions.is_empty() {
            continue; // fixed block
        }
        debug_assert_eq!(
            positions.len(),
            6,
            "an inverted SE3 block is free as a whole"
        );
        let r = stored.rotation.to_rotation_matrix().into_inner();
        let t = stored.translation.vector;
        let tr = t.cross_matrix() * r;
        let m = map.get_or_insert_with(|| DMatrix::identity(dim, dim));
        for a in 0..3 {
            for b in 0..3 {
                let at = |row: usize, col: usize| (positions[row], positions[col]);
                m[at(a, b)] = -r[(a, b)];
                m[at(a + 3, b)] = -tr[(a, b)];
                m[at(a + 3, b + 3)] = -r[(a, b)];
                m[at(a, b + 3)] = 0.0;
            }
        }
    }
    map
}

/// A coordinate's label, with `view<i>.` in front of a per-view one. An
/// inverted block's coordinates mix under the inversion, so a statement
/// about one of them names the block.
fn coordinate_label(labels: &BlockLabels, index: usize) -> String {
    let local = if labels.inverse_of.is_some() {
        labels.name.clone()
    } else {
        labels.coordinates[index].clone()
    };
    match labels.view {
        None => local,
        Some(view) => format!("view{view}.{local}"),
    }
}

/// Labels of the fixed coordinates: each one of a shared Euclidean block,
/// a fully fixed pose or per-view block by its name alone
/// (`view3.cam_se3_target`).
fn fixed_labels(ir: &ProblemIR, labels: &[BlockLabels]) -> Vec<String> {
    let mut out = Vec::new();
    for (block, names) in ir.params.iter().zip(labels) {
        if names.internal {
            continue;
        }
        let all_fixed = block.fixed.is_all_fixed(block.dim);
        let euclidean = block.manifold == ManifoldKind::Euclidean;
        match (names.view, all_fixed) {
            (Some(view), true) => out.push(format!("view{view}.{}", names.name)),
            (None, true) if !euclidean => out.push(names.name.clone()),
            (_, true) => {
                out.extend((0..names.coordinates.len()).map(|i| coordinate_label(names, i)))
            }
            (_, false) if euclidean => out.extend(
                (0..block.dim)
                    .filter(|&i| block.fixed.contains(i))
                    .map(|i| coordinate_label(names, i)),
            ),
            (_, false) => {}
        }
    }
    out
}

/// Labels for the blocks of a single-camera planar IR (the camera blocks of
/// a camera of model `camera`, `pose/<view>`, a laserline's `plane_n`,
/// `plane_d`, `plane_bend` and `plane_shape`, a target cover's `cover`, and the camera's `blur_shift`).
pub(crate) fn planar_block_labels(block: &ParamBlock, camera: CameraModelSpec) -> BlockLabels {
    if let Some(labels) = camera_block_labels(&block.name, camera, str::to_string) {
        return labels;
    }
    match block.name.as_str() {
        "plane_n" => BlockLabels::shared(PLANE_NORMAL, &PLANE_NORMAL_LABELS),
        "plane_d" => BlockLabels::shared(PLANE_DISTANCE, &[PLANE_DISTANCE]),
        PLANE_BEND_BLOCK => BlockLabels::shared(PLANE_BEND, &[PLANE_BEND]),
        PLANE_SHAPE_BLOCK => BlockLabels::shared(PLANE_SHAPE, &PLANE_SHAPE_LABELS),
        COVER_BLOCK => BlockLabels::shared(COVER_THICKNESS, &[COVER_THICKNESS]),
        BLUR_SHIFT_BLOCK => BlockLabels::shared(BLUR_SHIFT, &BLUR_SHIFT_LABELS),
        name => {
            let view = name
                .strip_prefix("pose/")
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| panic!("unexpected planar IR block {name}"));
            BlockLabels::view_pose(view, "cam_se3_target")
        }
    }
}

/// One uncertainty for cameras solved apart, from each camera's own
/// (`parts[i]` for camera `i`): the covariance is block-diagonal, labels gain
/// a `cam<i>.` prefix and each noise level names its camera when there is
/// more than one camera. The parts' fixed per-view parameters are dropped,
/// since their view indices are local to each camera's solve; `rig_fixed`
/// names what they stand for in the rig.
pub(crate) fn per_camera(parts: &[Uncertainty], rig_fixed: Vec<String>) -> Uncertainty {
    let multi_camera = parts.len() > 1;
    let prefix = |i: usize, label: &str| {
        if multi_camera {
            format!("cam{i}.{label}")
        } else {
            label.to_string()
        }
    };
    let prefixed = |i: usize, labels: &[String]| -> Vec<String> {
        labels.iter().map(|l| prefix(i, l)).collect()
    };
    let mut available = Vec::with_capacity(parts.len());
    for (i, part) in parts.iter().enumerate() {
        match part {
            Uncertainty::Available(cov) => available.push(cov),
            Uncertainty::Unavailable { reason } => {
                let reason = match reason {
                    UncertaintyUnavailable::RankDeficient { unobservable } => {
                        UncertaintyUnavailable::RankDeficient {
                            unobservable: prefixed(i, unobservable),
                        }
                    }
                    UncertaintyUnavailable::AtBound { labels } => UncertaintyUnavailable::AtBound {
                        labels: prefixed(i, labels),
                    },
                    other => other.clone(),
                };
                return Uncertainty::Unavailable { reason };
            }
        }
    }

    let n: usize = available.iter().map(|c| c.labels.len()).sum();
    let mut covariance = vec![vec![0.0; n]; n];
    let mut labels = Vec::with_capacity(n);
    let mut noise = Vec::new();
    let mut fixed = Vec::new();
    for (i, cov) in available.iter().enumerate() {
        debug_assert!(
            cov.views.is_empty(),
            "per-camera solves hold the views fixed"
        );
        let offset = labels.len();
        for (a, row) in cov.covariance.iter().enumerate() {
            covariance[offset + a][offset..offset + row.len()].copy_from_slice(row);
        }
        labels.extend(prefixed(i, &cov.labels));
        fixed.extend(
            cov.fixed
                .iter()
                .filter(|label| !label.starts_with("view"))
                .map(|label| prefix(i, label)),
        );
        noise.extend(cov.noise.iter().map(|level| {
            let mut level = level.clone();
            level.camera = multi_camera.then_some(i);
            level
        }));
    }
    fixed.extend(rig_fixed);
    let mut covariance = ParameterCovariance::new(
        labels,
        covariance,
        noise,
        available.iter().map(|c| c.num_residuals).sum(),
        available.iter().map(|c| c.dof).sum(),
    );
    covariance.fixed = fixed;
    covariance.view_scatter = available
        .iter()
        .filter_map(|c| c.view_scatter)
        .reduce(f64::max);
    covariance.second_order = per_camera_second_order(&available, prefix);
    Uncertainty::Available(covariance)
}

/// The second-order error of cameras solved apart: the worst camera's
/// combination, and the expected NEES pooled over every camera's
/// parameters. `None` unless every camera has one.
fn per_camera_second_order(
    parts: &[&ParameterCovariance],
    prefix: impl Fn(usize, &str) -> String,
) -> Option<SecondOrderError> {
    let seconds: Vec<&SecondOrderError> = parts
        .iter()
        .map(|c| c.second_order.as_ref())
        .collect::<Option<_>>()?;
    let (worst, max) = seconds
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.max_scatter_ratio.total_cmp(&b.1.max_scatter_ratio))?;
    let n: usize = parts.iter().map(|c| c.labels.len()).sum();
    let nees: f64 = parts
        .iter()
        .zip(&seconds)
        .map(|(c, s)| s.nees_ratio * c.labels.len() as f64)
        .sum();
    Some(SecondOrderError::new(
        max.max_scatter_ratio,
        if n > 0 { nees / n as f64 } else { 1.0 },
        max.combination
            .iter()
            .map(|t| CombinationTerm::new(prefix(worst, &t.label), t.weight))
            .collect(),
    ))
}

/// The thickness of a target's transparent cover, metres.
pub(crate) const COVER_THICKNESS: &str = "target.cover_thickness";

/// A camera's blur shift, pixels of shift per pixel of blur width, along
/// the image `u` and `v` axes.
const BLUR_SHIFT: &str = "blur_shift";
const BLUR_SHIFT_LABELS: [&str; 2] = ["blur_shift.u", "blur_shift.v"];

/// A laser plane's unit normal, reported by its three components (the
/// covariance of a unit vector has rank 2), and its signed distance.
const PLANE_NORMAL: &str = "plane.normal";
const PLANE_NORMAL_LABELS: [&str; 3] = ["plane.nx", "plane.ny", "plane.nz"];
const PLANE_DISTANCE: &str = "plane.d";
/// The bend of a laser's sheet, radians.
const PLANE_BEND: &str = "plane.bend";
/// The coefficients of the shape of a laser's sheet, by their order,
/// radians.
const PLANE_SHAPE: &str = "plane.shape";
const PLANE_SHAPE_LABELS: [&str; 4] = [
    "plane.shape3",
    "plane.shape4",
    "plane.shape5",
    "plane.shape6",
];

/// The names of a hand-eye calibration's two poses in mode `mode`: the
/// hand-eye (`gripper_se3_rig`, `rig_se3_base`) and the target's
/// (`base_se3_target`, `gripper_se3_target`). A single-camera problem names
/// its camera in place of the rig (`gripper_se3_cam`).
pub(crate) fn handeye_pose_names(mode: HandeyeMode, multi_camera: bool) -> (String, &'static str) {
    let rig = if multi_camera { "rig" } else { "cam" };
    match mode {
        HandeyeMode::EyeInHand => (format!("gripper_se3_{rig}"), "base_se3_target"),
        HandeyeMode::EyeToHand => (format!("{rig}_se3_base"), "gripper_se3_target"),
    }
}

/// The shape of a rig or hand-eye IR, for naming its blocks.
pub(crate) struct RigLabelling<'a> {
    /// Each camera's model, which names its blocks' coordinates.
    pub cameras: &'a [CameraModelSpec],
    /// Whether labels carry a `cam<i>.` prefix. Single-camera problems have
    /// none: their camera is the rig, and its camera-to-rig pose is the
    /// identity.
    pub multi_camera: bool,
    /// The hand-eye mode, which names the hand-eye and target poses.
    pub handeye_mode: Option<HandeyeMode>,
}

impl RigLabelling<'_> {
    /// Labels for every block of `ir` after `solution`.
    pub(crate) fn labels(&self, ir: &ProblemIR, solution: &BackendSolution) -> Vec<BlockLabels> {
        ir.params
            .iter()
            .map(|block| self.block(block, solution))
            .collect()
    }

    /// Labels for the blocks of the rig and hand-eye IRs: the camera blocks
    /// (`cam/<i>`, `proj/<i>`, `dist/<i>`, `sensor/<i>`), `extr/<i>` (stored as `rig_se3_cam`,
    /// reported as `cam_se3_rig`), `handeye`, `target` (`target_ref` in the
    /// laserline IR), `rig_pose/<view>`,
    /// `robot_delta/<view>`, each camera's laser plane `plane_n/<i>`,
    /// `plane_d/<i>` (in that camera's frame), a target cover's
    /// thickness `cover`, and each camera's blur shift `blur_shift/<i>`.
    fn block(&self, block: &ParamBlock, solution: &BackendSolution) -> BlockLabels {
        let (kind, index) = match block.name.split_once('/') {
            Some((kind, index)) => (
                kind,
                Some(
                    index
                        .parse::<usize>()
                        .unwrap_or_else(|_| panic!("unexpected rig IR block {}", block.name)),
                ),
            ),
            None => (block.name.as_str(), None),
        };
        let camera = |name: &str, coordinates: &[&str]| {
            let i = index.expect("per-camera blocks carry the camera index");
            let prefix = |s: &str| {
                if self.multi_camera {
                    format!("cam{i}.{s}")
                } else {
                    s.to_string()
                }
            };
            BlockLabels {
                view: None,
                name: prefix(name),
                coordinates: coordinates.iter().map(|c| prefix(c)).collect(),
                inverse_of: None,
                internal: false,
            }
        };
        let (handeye, target) = match self.handeye_mode {
            Some(mode) => handeye_pose_names(mode, self.multi_camera),
            None => (
                handeye_pose_names(HandeyeMode::EyeInHand, self.multi_camera).0,
                "rig_se3_target",
            ),
        };
        if let Some(i) = index
            && matches!(kind, "cam" | "proj" | "dist" | "sensor")
            && let Some(labels) = camera_block_labels(kind, self.cameras[i], |s| {
                if self.multi_camera {
                    format!("cam{i}.{s}")
                } else {
                    s.to_string()
                }
            })
        {
            return labels;
        }
        match (kind, index) {
            ("extr", Some(_)) => {
                let stored = se3_dvec_to_iso3(solution.params[&block.name].as_view())
                    .expect("an SE3 block holds a pose");
                let pose = camera("cam_se3_rig", &[]);
                let labels = BlockLabels::shared_pose(&pose.name).inverted(stored);
                if self.multi_camera {
                    labels
                } else {
                    labels.internal()
                }
            }
            ("handeye", None) => BlockLabels::shared_pose(&handeye),
            (COVER_BLOCK, None) => BlockLabels::shared(COVER_THICKNESS, &[COVER_THICKNESS]),
            (BLUR_SHIFT_BLOCK, Some(_)) => camera(BLUR_SHIFT, &BLUR_SHIFT_LABELS),
            ("target" | "target_ref", None) => BlockLabels::shared_pose(target),
            ("plane_n", Some(_)) => camera(PLANE_NORMAL, &PLANE_NORMAL_LABELS),
            ("plane_d", Some(_)) => camera(PLANE_DISTANCE, &[PLANE_DISTANCE]),
            ("rig_pose", Some(view)) => BlockLabels::view_pose(view, target),
            ("robot_delta", Some(view)) => BlockLabels {
                view: Some(view),
                ..BlockLabels::shared_pose("robot_delta")
            },
            _ => panic!("unexpected rig IR block {}", block.name),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::SolveReport;
    use crate::backend::covariance::{CovarianceEstimate, FamilyNoise};
    use crate::ir::FixedMask;
    use nalgebra::{DVector, Translation3, UnitQuaternion, Vector3};
    use vision_calibration_core::ResidualKind;

    fn ir() -> ProblemIR {
        let mut ir = ProblemIR::new();
        ir.add_param_block(
            "cam",
            4,
            ManifoldKind::Euclidean,
            FixedMask::all_free(),
            None,
        );
        ir.add_param_block(
            "dist",
            5,
            ManifoldKind::Euclidean,
            FixedMask::fix_indices(&[2]),
            None,
        );
        ir.add_param_block(
            "pose/0",
            7,
            ManifoldKind::SE3,
            FixedMask::all_fixed(7),
            None,
        );
        ir.add_param_block("pose/1", 7, ManifoldKind::SE3, FixedMask::all_free(), None);
        ir
    }

    fn labels(ir: &ProblemIR) -> Vec<BlockLabels> {
        ir.params
            .iter()
            .map(|b| {
                planar_block_labels(
                    b,
                    CameraModelSpec::pinhole(
                        crate::ir::DistortionKind::BrownConrady5,
                        crate::ir::SensorKind::Identity,
                    ),
                )
            })
            .collect()
    }

    fn noise() -> Vec<FamilyNoise> {
        vec![FamilyNoise {
            family: ResidualKind::Reprojection,
            num_residuals: 100,
            sigma: 0.25,
            whitened: false,
        }]
    }

    fn estimate(coordinates: Vec<Coordinate>, matrix: DMatrix<f64>) -> ParamUncertainty {
        let n = coordinates.len();
        ParamUncertainty::Available(Box::new(CovarianceEstimate {
            coordinates,
            matrix,
            num_residuals: 100,
            dof: 100 - n,
            view_scatter: None,
            group_scatter: Vec::new(),
            variance_factor: None,
            second_order: None,
        }))
    }

    #[test]
    fn splits_shared_and_per_view_coordinates() {
        let ir = ir();
        let mut coordinates: Vec<Coordinate> =
            (0..4).map(|index| Coordinate { block: 0, index }).collect();
        coordinates.extend([0, 1, 3, 4].map(|index| Coordinate { block: 1, index }));
        coordinates.extend((0..6).map(|index| Coordinate { block: 3, index }));
        let n = coordinates.len();
        let matrix = DMatrix::from_fn(n, n, |i, j| if i == j { (i + 1) as f64 } else { 0.0 });
        let Uncertainty::Available(c) =
            labelled(&ir, &estimate(coordinates, matrix), &noise(), &labels(&ir))
        else {
            panic!("available");
        };
        assert_eq!(c.labels, ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"]);
        assert_eq!(c.std_dev("p2"), Some(8f64.sqrt()));
        assert_eq!(c.views.len(), 1);
        assert_eq!(c.views[0].view, 1);
        assert_eq!(c.views[0].labels[5], "cam_se3_target.tz");
        assert_eq!(c.views[0].covariance[5][5], 14.0);
        assert_eq!(c.fixed, ["k3", "view0.cam_se3_target"]);
        assert_eq!(c.noise[0].level, NoiseLevel::Sigma(0.25));
    }

    #[test]
    fn unavailable_reasons_carry_labels() {
        let ir = ir();
        let solve = ParamUncertainty::Unavailable(UnavailableReason::RankDeficient {
            unobservable: vec![
                Coordinate { block: 0, index: 2 },
                Coordinate { block: 3, index: 5 },
            ],
        });
        assert_eq!(
            labelled(&ir, &solve, &noise(), &labels(&ir)),
            Uncertainty::Unavailable {
                reason: UncertaintyUnavailable::RankDeficient {
                    unobservable: vec!["cx".into(), "view1.cam_se3_target.tz".into()],
                }
            }
        );
    }

    /// The covariance of an inverted pose is that of the inverse's
    /// right-perturbation coordinates: pushing samples `T·Exp(δ)` through
    /// the inversion and taking `log(T⁻¹⁻¹·(T·Exp(δ))⁻¹)` gives `−Ad_T δ`.
    #[test]
    fn inverted_pose_covariance_matches_the_mapped_perturbation() {
        let stored = Iso3::from_parts(
            Translation3::new(0.12, -0.03, 0.4),
            UnitQuaternion::from_euler_angles(0.2, -0.1, 0.3),
        );
        let mut ir = ProblemIR::new();
        ir.add_param_block("extr/1", 7, ManifoldKind::SE3, FixedMask::all_free(), None);
        let coordinates: Vec<Coordinate> =
            (0..6).map(|index| Coordinate { block: 0, index }).collect();
        // One direction at a time: Σ = e_k e_kᵀ maps to column k of −Ad_T.
        for k in 0..6 {
            let matrix = DMatrix::from_fn(6, 6, |i, j| if i == k && j == k { 1.0 } else { 0.0 });
            let labels = vec![BlockLabels::shared_pose("cam1.cam_se3_rig").inverted(stored)];
            let Uncertainty::Available(c) = labelled(
                &ir,
                &estimate(coordinates.clone(), matrix),
                &noise(),
                &labels,
            ) else {
                panic!("available");
            };
            // Finite-difference image of a small step along e_k.
            let h = 1e-6;
            let mut delta = [0.0; 6];
            delta[k] = h;
            let step = Iso3::from_parts(
                Translation3::from(Vector3::new(delta[3], delta[4], delta[5])),
                UnitQuaternion::from_scaled_axis(Vector3::new(delta[0], delta[1], delta[2])),
            );
            let moved = (stored * step).inverse();
            let rel = stored * moved; // (T⁻¹)⁻¹ · T'⁻¹
            let w = rel.rotation.scaled_axis() / h;
            let v = rel.translation.vector / h;
            let column = [w.x, w.y, w.z, v.x, v.y, v.z];
            for i in 0..6 {
                for j in 0..6 {
                    let expected = column[i] * column[j];
                    assert!(
                        (c.covariance[i][j] - expected).abs() < 1e-5,
                        "k={k} ({i},{j}): {} vs {expected}",
                        c.covariance[i][j]
                    );
                }
            }
            assert_eq!(c.labels[0], "cam1.cam_se3_rig.rx");
        }
    }

    #[test]
    fn fully_fixed_poses_are_named_and_internal_blocks_omitted() {
        let mut ir = ProblemIR::new();
        ir.add_param_block(
            "extr/0",
            7,
            ManifoldKind::SE3,
            FixedMask::all_fixed(7),
            None,
        );
        ir.add_param_block(
            "handeye",
            7,
            ManifoldKind::SE3,
            FixedMask::all_fixed(7),
            None,
        );
        let solve = estimate(Vec::new(), DMatrix::zeros(0, 0));
        let labels = vec![
            BlockLabels::shared_pose("cam_se3_rig").internal(),
            BlockLabels::shared_pose("gripper_se3_cam"),
        ];
        let Uncertainty::Available(c) = labelled(&ir, &solve, &noise(), &labels) else {
            panic!("available");
        };
        assert_eq!(c.fixed, ["gripper_se3_cam"]);
    }

    #[test]
    fn laserline_rig_blocks_are_named_per_camera() {
        let mut ir = ProblemIR::new();
        let free = FixedMask::all_free;
        ir.add_param_block("extr/1", 7, ManifoldKind::SE3, free(), None);
        ir.add_param_block("handeye", 7, ManifoldKind::SE3, free(), None);
        ir.add_param_block("target_ref", 7, ManifoldKind::SE3, free(), None);
        ir.add_param_block("plane_n/1", 3, ManifoldKind::S2, free(), None);
        ir.add_param_block("plane_d/1", 1, ManifoldKind::Euclidean, free(), None);
        let solution = BackendSolution {
            params: [(
                "extr/1".to_string(),
                DVector::from_row_slice(&[0.0, 0.0, 0.0, 1.0, 0.1, 0.0, 0.0]),
            )]
            .into(),
            solve_report: SolveReport::new(0.0, 0),
            noise: Vec::new(),
            uncertainty: ParamUncertainty::Unavailable(UnavailableReason::NotConverged),
            last_iterate: None,
        };
        let labels = RigLabelling {
            cameras: &[],
            multi_camera: true,
            handeye_mode: Some(HandeyeMode::EyeToHand),
        }
        .labels(&ir, &solution);
        let names: Vec<_> = labels.iter().map(|l| l.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "cam1.cam_se3_rig",
                "rig_se3_base",
                "gripper_se3_target",
                "cam1.plane.normal",
                "cam1.plane.d"
            ]
        );
        assert_eq!(
            labels[3].coordinates,
            ["cam1.plane.nx", "cam1.plane.ny", "cam1.plane.nz"]
        );
        assert_eq!(labels[4].coordinates, ["cam1.plane.d"]);
    }

    #[test]
    fn cameras_solved_apart_merge_block_diagonally() {
        let part = |sigma: f64| {
            Uncertainty::Available({
                let mut value = ParameterCovariance::new(
                    vec!["plane.d".into()],
                    vec![vec![sigma * sigma]],
                    vec![ResidualNoise::new(
                        ResidualKind::LaserLine,
                        NoiseLevel::Sigma(sigma),
                        50,
                    )],
                    50,
                    49,
                );
                value.fixed = vec!["fx".into(), "view0.cam_se3_target".into()];
                value
            })
        };
        let Uncertainty::Available(c) =
            per_camera(&[part(1.0), part(2.0)], vec!["view0.rig_se3_target".into()])
        else {
            panic!("available");
        };
        assert_eq!(c.labels, ["cam0.plane.d", "cam1.plane.d"]);
        assert_eq!(c.covariance, [[1.0, 0.0], [0.0, 4.0]]);
        assert_eq!(c.fixed, ["cam0.fx", "cam1.fx", "view0.rig_se3_target"]);
        assert_eq!(c.noise[1].camera, Some(1));
        assert_eq!((c.num_residuals, c.dof), (100, 98));

        let rank_deficient = Uncertainty::Unavailable {
            reason: UncertaintyUnavailable::RankDeficient {
                unobservable: vec!["plane.nx".into()],
            },
        };
        assert_eq!(
            per_camera(&[part(1.0), rank_deficient], Vec::new()),
            Uncertainty::Unavailable {
                reason: UncertaintyUnavailable::RankDeficient {
                    unobservable: vec!["cam1.plane.nx".into()]
                }
            }
        );
    }
}
