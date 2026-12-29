//! A finished rig calibration against a fresh snap of its target.
//!
//! Cameras move in their mounts: after a transport, a collision, a change of
//! temperature. A calibration does not show it, since it holds its own views
//! only. [`check_snap`] takes a new image of the target per camera, taken at
//! any pose and not used in the calibration, and says in metres how far the
//! cameras disagree about where the target is.

use nalgebra::{Matrix3, Matrix6, Vector3};
use serde::{Deserialize, Serialize};
use vision_calibration_core::{
    BlurShift, BlurSpread, CameraFix, CameraModel, CameraParams, CorrespondenceView, Iso3, NoMeta,
    Pt2, Pt3, ReprojectionStats, RigDataset, RigView, RigViewObs, TargetCover, Uncertainty,
    UncertaintyUnavailable, stated_covariance,
};
use vision_calibration_optim::{
    BackendSolveOptions, RigExtrinsicsParams, RigExtrinsicsSolveOptions, RobustLoss,
    SolveTermination, optimize_rig_extrinsics,
};

use super::laser_snap::{CrossingOptions, LaserCrossing, LaserSnapLine, SnapModel};
use super::{prediction_errors, seed_view_pose};
use crate::Error;
use crate::common::CalibratedCameras;

/// The fewest features a pose of a flat target is found from.
const MIN_POSE_FEATURES: usize = 4;

/// A feature is a bad detection when its error against its own camera's
/// pose of the target exceeds this many σ of that camera's features. Of
/// Gaussian features one in 270 000 does.
const OUTLIER_SIGMAS: f64 = 5.0;

/// No feature nearer than this is a bad detection, however exact the
/// others are, pixels.
const OUTLIER_FLOOR_PX: f64 = 0.1;

/// The median length of a 2-vector of independent unit normals, `√(2 ln 2)`.
const MEDIAN_ERROR_PER_SIGMA: f64 = 1.177_410_022_515_474_7;

/// Fits and selections until the bad detections stay the same; two or
/// three are usual.
const MAX_ROUNDS: usize = 10;

/// How [`check_snap`] judges a snap.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct SnapCheckOptions {
    /// A camera with fewer features than this is left out of the target's
    /// pose and has no offset (at least 4, what a pose takes). Default `10`:
    /// a camera's noise is estimated from its own features, and from 10 of
    /// them to about 20 %. How much such a camera can tell is in its σ.
    pub min_features: usize,
    /// How the laser lines are fitted near a crossing. The default suits a
    /// flat target.
    pub crossing: CrossingOptions,
}

impl Default for SnapCheckOptions {
    fn default() -> Self {
        Self {
            min_features: 10,
            crossing: CrossingOptions::default(),
        }
    }
}

impl SnapCheckOptions {
    /// `min_features` per camera, and `crossing` for the laser lines.
    pub fn new(min_features: usize, crossing: CrossingOptions) -> Self {
        Self {
            min_features,
            crossing,
        }
    }

    fn validate(&self) -> Result<(), Error> {
        if self.min_features < MIN_POSE_FEATURES {
            return Err(Error::invalid_input(format!(
                "min_features must be at least {MIN_POSE_FEATURES}, got {}",
                self.min_features
            )));
        }
        self.crossing.validate()
    }
}

/// How far one camera's own pose of the target is from the pose all cameras
/// share.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum CameraOffset {
    /// The offset, taken at the centre of the features the camera sees.
    ///
    /// The shared pose is a compromise of all cameras, this one included, so
    /// an offset tells that the cameras disagree, and not by itself which
    /// one has moved. When one camera of many has moved, it shows most of the
    /// motion and the others little. With two cameras that see the same part
    /// of the target from two sides, a sideways motion of one also moves the
    /// point where their rays meet: both show an offset, along the normal
    /// for the most part, that can be larger than the motion. What two
    /// cameras disagree by is the difference between their own poses.
    ///
    /// The two σ hold the noise of the features only. An offset of several σ
    /// is an error of the calibration, or of the detector or the target.
    Measured {
        /// The target's pose in the rig as this camera alone sees it.
        #[cfg_attr(
            feature = "schemars",
            schemars(with = "vision_calibration_core::Iso3Schema")
        )]
        rig_se3_target: Iso3,
        /// The offset along the target's normal, metres, positive toward
        /// the camera.
        height_m: f64,
        /// Standard deviation of `height_m`, metres.
        height_sigma_m: f64,
        /// The length of the offset in the target's plane, metres.
        in_plane_m: f64,
        /// The root mean square of `in_plane_m` that noise alone gives,
        /// metres.
        in_plane_sigma_m: f64,
    },
    /// The camera has no offset.
    NotAvailable {
        /// Why.
        reason: NoOffset,
    },
}

/// Why a camera has no offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum NoOffset {
    /// Fewer features than [`SnapCheckOptions::min_features`], or none.
    TooFewFeatures,
    /// The features do not determine a pose: they lie on a line, or do not
    /// fit the target.
    UndeterminedPose,
    /// No other camera can be compared with: the shared pose is this
    /// camera's own.
    OnlyCamera,
}

/// One camera in a [`SnapCheck`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct SnapCamera {
    /// The camera.
    pub camera: usize,
    /// The features it sees; 0 when it does not see the target.
    pub features: usize,
    /// Those left out as bad detections: farther than 5 σ, and 0.1 px, from
    /// where the camera's other features put them. The calibration's
    /// extrinsics have no part in this.
    pub outliers: usize,
    /// The distances between the features and their predictions at the shared
    /// pose, bad detections left out; absent when there are none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reprojection: Option<ReprojectionStats>,
    /// How far the camera's own pose of the target is from the shared one.
    pub offset: CameraOffset,
}

/// A calibration against a fresh snap of its target.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schemars", derive(schemars::JsonSchema))]
#[non_exhaustive]
pub struct SnapCheck {
    /// The target's pose in the rig that fits the features of all cameras
    /// best, with the calibration held.
    #[cfg_attr(
        feature = "schemars",
        schemars(with = "vision_calibration_core::Iso3Schema")
    )]
    pub rig_se3_target: Iso3,
    /// The distances between the features and their predictions at that
    /// pose, over the cameras it was found from, bad detections left out.
    pub reprojection: ReprojectionStats,
    /// Every camera of the rig, in camera order.
    pub cameras: Vec<SnapCamera>,
    /// The laser line of each camera that has one in the snap, as in
    /// [`LaserSnap`](super::LaserSnap), its heights against
    /// `rig_se3_target`. Empty without laser pixels.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lines: Vec<LaserSnapLine>,
    /// The crossings of the lines, as in [`LaserSnap`](super::LaserSnap).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub crossings: Vec<LaserCrossing>,
}

/// Whether the rig calibration `export` still holds, from one fresh snap of
/// the target: an image per camera, taken at one moment, at any pose, not
/// used in the calibration.
///
/// `features` has one entry per camera of the rig, `None` where the camera
/// does not see the target. One pose of the target is fitted to the features
/// of all cameras with the calibration held, and each camera's own pose of
/// the target is compared with it ([`CameraOffset`]). A cover over the target
/// and the blur shifts that the export states are applied, so the snap is of
/// the target the rig was calibrated with, or of one with the same cover.
///
/// `laser_pixels`, one entry per camera, adds what the rig's lasers measure
/// of the target ([`laser_snap`](super::laser_snap)): the height of each
/// line against the pose found, and the crossings.
///
/// A bad detection is found among the features of its own camera, not by the
/// calibration, so a camera that has moved is not mistaken for a set of bad
/// detections, and the offsets grow in proportion to the error.
///
/// The result has no verdict: what is acceptable depends on the rig and on
/// what it measures. It cannot see an error that moves every camera alike,
/// nor the hand-eye.
///
/// # Errors
///
/// - [`Error::InvalidInput`] for an export of one camera, a number of
///   entries that is not the number of cameras, a feature that is not
///   finite, invalid `options`, or laser pixels with an export without laser
///   sheets or one that [`laser_snap`](super::laser_snap) refuses.
/// - [`Error::Core`] when some cameras' features state covariances and
///   others' do not, and [`Error::MissingBlur`] when the export has blur
///   shifts and a feature has no blur.
/// - [`Error::InsufficientData`] when every camera has fewer than
///   [`min_features`](SnapCheckOptions::min_features) features, and
///   [`Error::Numerical`] when no camera's features determine a pose or the
///   shared pose is not found.
pub fn check_snap<E: CalibratedCameras + ?Sized>(
    export: &E,
    features: &RigViewObs,
    laser_pixels: Option<&[Option<Vec<Pt2>>]>,
    options: &SnapCheckOptions,
) -> Result<SnapCheck, Error> {
    options.validate()?;
    let rig = Rig::new(export)?;
    rig.check(features)?;
    let lasers = laser_pixels
        .map(|pixels| {
            check_count("laser_pixels", pixels.len(), rig.cameras.len())?;
            let scene = export.laser_scene().ok_or_else(|| {
                Error::invalid_input(format!(
                    "laser pixels are given, and a {} result has no laser sheets",
                    super::report::name(&export.kind())
                ))
            })?;
            Ok::<_, Error>((SnapModel::new(&scene)?, pixels))
        })
        .transpose()?;

    // Each camera on its own: which features are bad, and a pose to start
    // the shared one from.
    let own: Vec<Result<OwnFit, NoOffset>> = features
        .cameras
        .iter()
        .enumerate()
        .map(|(camera, obs)| match obs {
            Some(obs) => rig.own_fit(camera, obs, options.min_features),
            None => Err(NoOffset::TooFewFeatures),
        })
        .collect();
    let compared = own.iter().flatten().count();
    if compared == 0 {
        let most = features.cameras.iter().flatten().map(|obs| obs.len()).max();
        let got = most.unwrap_or(0);
        return Err(if got < options.min_features {
            Error::InsufficientData {
                need: options.min_features,
                got,
            }
        } else {
            Error::numerical("no camera's features determine a pose of the target")
        });
    }
    let shared = rig.shared_fit(&own)?;

    let mut all_errors = Vec::new();
    let mut cameras = Vec::with_capacity(own.len());
    for (camera, fit) in own.iter().enumerate() {
        let seen = features.cameras[camera].as_ref();
        let judged = fit.as_ref().map(|fit| &fit.obs).ok().or(seen);
        let cam_se3_target = rig.cam_se3_rig[camera] * shared.pose;
        let errors: Vec<f64> = judged
            .map(|obs| rig.errors(camera, &cam_se3_target, obs))
            .unwrap_or_default()
            .into_iter()
            .flatten()
            .collect();
        let offset = match fit {
            Err(reason) => CameraOffset::NotAvailable { reason: *reason },
            Ok(_) if compared == 1 => CameraOffset::NotAvailable {
                reason: NoOffset::OnlyCamera,
            },
            Ok(fit) => rig.offset(camera, fit, &shared),
        };
        if fit.is_ok() {
            all_errors.extend_from_slice(&errors);
        }
        let features = seen.map_or(0, CorrespondenceView::len);
        cameras.push(SnapCamera {
            camera,
            features,
            outliers: fit.as_ref().map_or(0, |fit| features - fit.obs.len()),
            reprojection: (!errors.is_empty()).then(|| ReprojectionStats::from_errors(&errors)),
            offset,
        });
    }

    let (lines, crossings) = match lasers {
        Some((model, pixels)) => {
            let pixels: Vec<Vec<[f64; 2]>> = pixels
                .iter()
                .map(|line| line.iter().flatten().map(|p| [p.x, p.y]).collect())
                .collect();
            model.measure(&shared.pose, &pixels, &options.crossing)?
        }
        None => Default::default(),
    };
    Ok(SnapCheck {
        rig_se3_target: shared.pose,
        reprojection: ReprojectionStats::from_errors(&all_errors),
        cameras,
        lines,
        crossings,
    })
}

fn check_count(what: &str, got: usize, cameras: usize) -> Result<(), Error> {
    if got == cameras {
        return Ok(());
    }
    Err(Error::invalid_input(format!(
        "{what} has {got} entries and the rig {cameras} cameras; give one per camera, empty for \
         a camera without any"
    )))
}

/// The features of one camera without its bad detections, and the pose they
/// give.
struct OwnFit {
    obs: CorrespondenceView,
    cam_se3_target: Iso3,
}

/// A pose of the target in the rig fitted by least squares.
struct PoseFit {
    pose: Iso3,
    /// The covariance of the pose's tangent `[rx ry rz tx ty tz]`
    /// (`T·Exp(δ)`) and its factor of the residuals' noise; `None` for an
    /// exact fit.
    covariance: Option<(Matrix6<f64>, f64)>,
}

/// What an export states of its cameras.
struct Rig {
    cameras: Vec<CameraParams>,
    models: Vec<CameraModel>,
    /// Every parameter of each camera.
    fix: Vec<CameraFix>,
    cam_se3_rig: Vec<Iso3>,
    cover: Option<TargetCover>,
    /// One per camera, or none.
    shifts: Vec<BlurShift>,
}

impl Rig {
    fn new<E: CalibratedCameras + ?Sized>(export: &E) -> Result<Self, Error> {
        let cameras = export.camera_params();
        let cam_se3_rig = export.cam_se3_rig();
        let (cover, shifts) = export.target_terms();
        if cameras.len() < 2 {
            return Err(Error::invalid_input(format!(
                "check_snap compares the cameras of a rig, and this {} result has {}",
                super::report::name(&export.kind()),
                cameras.len()
            )));
        }
        if cam_se3_rig.len() != cameras.len()
            || !(shifts.is_empty() || shifts.len() == cameras.len())
        {
            return Err(Error::invalid_input(format!(
                "the export has {} cameras, {} camera poses and {} blur shifts",
                cameras.len(),
                cam_se3_rig.len(),
                shifts.len()
            )));
        }
        let models = cameras
            .iter()
            .map(CameraParams::build)
            .collect::<Result<_, _>>()?;
        let fix = cameras
            .iter()
            .enumerate()
            .map(|(camera, params)| {
                params.spec().map(CameraFix::all).ok_or_else(|| {
                    Error::invalid_input(format!(
                        "camera {camera} has a general homography sensor, which is not supported"
                    ))
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            cameras,
            models,
            fix,
            cam_se3_rig,
            cover,
            shifts,
        })
    }

    /// Check the snap's features against the rig.
    fn check(&self, features: &RigViewObs) -> Result<(), Error> {
        check_count("features", features.cameras.len(), self.cameras.len())?;
        for (camera, obs) in features.cameras.iter().enumerate() {
            let Some(obs) = obs else { continue };
            let finite = |(p, q): (&Pt3, &Pt2)| p.iter().chain(q.iter()).all(|v| v.is_finite());
            if obs.points_3d.len() != obs.points_2d.len() || !obs.iter().all(finite) {
                return Err(Error::invalid_input(format!(
                    "camera {camera}: the features must be pairs of finite points"
                )));
            }
            let blurs = BlurSpread::of([obs]);
            if !self.shifts.is_empty() && blurs.without_blur > 0 {
                return Err(Error::MissingBlur {
                    camera,
                    without: blurs.without_blur,
                    total: obs.len(),
                });
            }
        }
        stated_covariance(features.cameras.iter().flatten())?;
        Ok(())
    }

    /// The distance of each feature from its prediction, pixels; `None`
    /// where the point does not project.
    fn errors(
        &self,
        camera: usize,
        cam_se3_target: &Iso3,
        obs: &CorrespondenceView,
    ) -> Vec<Option<f64>> {
        prediction_errors(
            &self.models[camera],
            cam_se3_target,
            obs,
            self.cover.as_ref(),
            self.shifts.get(camera),
        )
    }

    /// The least-squares pose of the target over `views`, the features of a
    /// camera each, from `start`, with the calibration held.
    ///
    /// # Errors
    ///
    /// When the solve fails, or the features do not determine the pose.
    fn fit(&self, views: &[(usize, &CorrespondenceView)], start: Iso3) -> Result<PoseFit, Error> {
        let of = |v: &(usize, &CorrespondenceView)| v.0;
        let cameras: Vec<CameraParams> =
            views.iter().map(|v| self.cameras[of(v)].clone()).collect();
        let shifts = (!self.shifts.is_empty())
            .then(|| views.iter().map(|v| self.shifts[of(v)]).collect::<Vec<_>>());
        let options = RigExtrinsicsSolveOptions {
            robust_loss: RobustLoss::None,
            fix: views.iter().map(|v| self.fix[of(v)].clone()).collect(),
            fix_extrinsics: vec![true; views.len()],
            ..Default::default()
        };
        let extrinsics = views.iter().map(|v| self.cam_se3_rig[of(v)]).collect();
        let initial = RigExtrinsicsParams::new(cameras, extrinsics, vec![start])
            .with_target_cover(self.cover)
            .with_blur_shifts(shifts);
        let obs = RigViewObs::new(views.iter().map(|v| Some(v.1.clone())).collect());
        let dataset = RigDataset::new(vec![RigView::new(obs, NoMeta)], views.len())?;
        let solved =
            optimize_rig_extrinsics(dataset, initial, options, BackendSolveOptions::default())?;
        if !solved
            .report
            .termination
            .is_none_or(SolveTermination::is_converged)
        {
            return Err(Error::numerical("the target's pose did not converge"));
        }
        let covariance = match &solved.uncertainty {
            Uncertainty::Available(c) => c.views.first().and_then(|view| {
                debug_assert!(view.labels[0].ends_with(".rx") && view.labels[5].ends_with(".tz"));
                let matrix = Matrix6::from_fn(|i, j| view.covariance[i][j]);
                Some((matrix, c.variance_factor?))
            }),
            Uncertainty::Unavailable {
                reason: reason @ UncertaintyUnavailable::RankDeficient { .. },
            } => {
                return Err(Error::CovarianceUnavailable {
                    reason: reason.clone(),
                });
            }
            Uncertainty::Unavailable { .. } => None,
        };
        Ok(PoseFit {
            pose: solved.params.rig_se3_target[0],
            covariance,
        })
    }

    /// Camera `camera`'s own pose of the target without its bad detections,
    /// from its features alone.
    fn own_fit(
        &self,
        camera: usize,
        obs: &CorrespondenceView,
        min_features: usize,
    ) -> Result<OwnFit, NoOffset> {
        if obs.len() < min_features {
            return Err(NoOffset::TooFewFeatures);
        }
        let rig_se3_cam = self.cam_se3_rig[camera].inverse();
        let mut cam_se3_target = seed_view_pose(
            &self.models[camera],
            &self.cameras[camera].intrinsics,
            &obs.points_3d,
            &obs.points_2d,
        )
        .ok_or(NoOffset::UndeterminedPose)?;
        let mut kept: Vec<usize> = Vec::new();
        let mut good = obs.clone();
        for _ in 0..MAX_ROUNDS {
            let next = good_features(&self.errors(camera, &cam_se3_target, obs));
            if next == kept {
                break;
            }
            if next.len() < min_features {
                return Err(NoOffset::TooFewFeatures);
            }
            kept = next;
            good = select(obs, &kept);
            let fit = self
                .fit(&[(camera, &good)], rig_se3_cam * cam_se3_target)
                .map_err(|_| NoOffset::UndeterminedPose)?;
            cam_se3_target = self.cam_se3_rig[camera] * fit.pose;
        }
        Ok(OwnFit {
            obs: good,
            cam_se3_target,
        })
    }

    /// The pose of the target that all cameras share, from the camera's own
    /// pose that fits the others best.
    fn shared_fit(&self, own: &[Result<OwnFit, NoOffset>]) -> Result<PoseFit, Error> {
        let used: Vec<(usize, &OwnFit)> = own
            .iter()
            .enumerate()
            .filter_map(|(camera, fit)| Some((camera, fit.as_ref().ok()?)))
            .collect();
        let misfit = |pose: &Iso3| -> f64 {
            used.iter()
                .flat_map(|(c, fit)| self.errors(*c, &(self.cam_se3_rig[*c] * pose), &fit.obs))
                .map(|e| e.unwrap_or(f64::INFINITY))
                .sum()
        };
        let start = used
            .iter()
            .map(|(c, fit)| self.cam_se3_rig[*c].inverse() * fit.cam_se3_target)
            .min_by(|a, b| misfit(a).total_cmp(&misfit(b)))
            .ok_or_else(|| Error::numerical("no camera has a pose of the target"))?;
        let views: Vec<_> = used.iter().map(|(c, fit)| (*c, &fit.obs)).collect();
        self.fit(&views, start)
            .map_err(|err| Error::numerical(format!("the target's pose over all cameras: {err}")))
    }

    /// Camera `camera`'s own pose of the target against the shared one.
    fn offset(&self, camera: usize, own: &OwnFit, shared: &PoseFit) -> CameraOffset {
        // From the shared pose, so that both are in one minimum: a flat
        // target has a second one, tilted the other way.
        let Ok(fit) = self.fit(&[(camera, &own.obs)], shared.pose) else {
            return CameraOffset::NotAvailable {
                reason: NoOffset::UndeterminedPose,
            };
        };
        let n = own.obs.len() as f64;
        let sum: Vector3<f64> = own.obs.points_3d.iter().map(|p| p.coords).sum();
        let centre = Pt3::from(sum / n);
        let moved = shared.pose.inverse() * (fit.pose * centre) - centre;
        let camera_z = (self.cam_se3_rig[camera] * shared.pose)
            .inverse_transform_point(&Pt3::origin())
            .z;
        let variance = offset_covariance(&fit, shared, &centre.coords);
        CameraOffset::Measured {
            rig_se3_target: fit.pose,
            height_m: moved.z * camera_z.signum(),
            height_sigma_m: variance[(2, 2)].max(0.0).sqrt(),
            in_plane_m: moved.xy().norm(),
            in_plane_sigma_m: (variance[(0, 0)] + variance[(1, 1)]).max(0.0).sqrt(),
        }
    }
}

/// The covariance of the target's point `centre` at the pose `own` against
/// the same point at `shared`, from the noise of the features.
///
/// The features behind `own` are among those behind `shared`, so with one
/// noise level the variance of the difference is the difference of the
/// variances (Hausman). Both are put on the camera's own noise level, which
/// an error of the calibration does not raise.
///
/// The two are evaluated at two poses. Where the other cameras add next to
/// nothing, a variance can so come out just below zero; the caller takes it
/// as zero. An exact fit has no noise.
fn offset_covariance(own: &PoseFit, shared: &PoseFit, centre: &Vector3<f64>) -> Matrix3<f64> {
    let (Some((own, noise)), Some((shared, shared_noise))) = (own.covariance, shared.covariance)
    else {
        return Matrix3::zeros();
    };
    let difference = own - shared * (noise / shared_noise);
    // A point moves by ω × c + v under the tangent (ω, v).
    let mut jacobian = nalgebra::Matrix3x6::zeros();
    jacobian
        .fixed_view_mut::<3, 3>(0, 0)
        .copy_from(&-centre.cross_matrix());
    jacobian
        .fixed_view_mut::<3, 3>(0, 3)
        .copy_from(&Matrix3::identity());
    jacobian * difference * jacobian.transpose()
}

/// The features whose errors are not those of bad detections.
fn good_features(errors: &[Option<f64>]) -> Vec<usize> {
    let finite: Vec<f64> = errors.iter().flatten().copied().collect();
    let median = ReprojectionStats::from_errors(&finite)
        .median
        .unwrap_or(0.0);
    let limit = (OUTLIER_SIGMAS * median / MEDIAN_ERROR_PER_SIGMA).max(OUTLIER_FLOOR_PX);
    (0..errors.len())
        .filter(|&i| errors[i].is_some_and(|e| e <= limit))
        .collect()
}

/// The points `kept` of `obs`, with their covariances and blurs.
fn select(obs: &CorrespondenceView, kept: &[usize]) -> CorrespondenceView {
    let points_3d = kept.iter().map(|&i| obs.points_3d[i]).collect();
    let points_2d = kept.iter().map(|&i| obs.points_2d[i]).collect();
    let view = match obs.covariances() {
        Some(cov) => {
            let cov = kept.iter().map(|&i| cov[i]).collect();
            CorrespondenceView::new_with_covariances(points_3d, points_2d, cov)
        }
        None => CorrespondenceView::new(points_3d, points_2d),
    };
    view.and_then(|view| view.with_blur(kept.iter().map(|&i| obs.blur(i)).collect()))
        .expect("each list has one entry per kept point")
}

#[cfg(test)]
mod tests;
