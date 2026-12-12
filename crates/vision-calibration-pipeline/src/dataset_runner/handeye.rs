//! `DatasetSpec → SingleCamHandeyeInput` converter for the
//! `SingleCamHandeye` topology.
//!
//! Detection mirrors the planar converter (one camera, ROI-aware,
//! cached); pose loading and pose-to-view matching are shared with the
//! rig hand-eye converter (`poses.rs`). Views the view filter rejects
//! are dropped — `by_index` pose alignment is preserved because poses pair
//! with the *pre-drop* image index.

use std::path::{Path, PathBuf};

use vision_calibration_core::{RunControl, View};
use vision_calibration_dataset::{DatasetSpec, ProblemKind, validate};

use crate::common::RobotPoseMeta;
use crate::single_cam_handeye::SingleCamHandeyeInput;

use super::convert_options::{ConvertOptions, kept};
use super::pairing::pair_views;
use super::poses::{load_manifest_robot_poses, match_poses_to_tokens};
use super::require_pose_pairing;
use super::{
    Detection, ImageProgress, RejectReason, RejectedDetection, RunError, detect_features,
    expand_camera_images, features_to_obs, pattern_repr, target_to_detector_config,
    view_filter::{ViewFilter, no_usable_views},
};

/// Result of a single-camera hand-eye dataset conversion.
#[derive(Debug)]
#[non_exhaustive]
pub struct HandeyeRunResult {
    /// The IR ready to feed into `CalibrationSession::set_input`.
    pub input: SingleCamHandeyeInput,
    /// One source image path per accepted view, in the same order.
    /// Used to populate the export's `image_manifest` after the solve.
    pub view_paths: Vec<PathBuf>,
    /// Number of accepted views.
    pub usable_views: usize,
    /// Total number of images attempted.
    pub total_views: usize,
    /// The detections left out, in view order, each with its reason.
    pub rejected: Vec<RejectedDetection>,
}

/// Convert a single-camera + robot-poses manifest + cache into a
/// [`SingleCamHandeyeInput`] for `SingleCamHandeye`.
///
/// `control` as for [`build_planar_input`](super::build_planar_input).
///
/// A manifest that sets `detector.ringgrid.distortion_aware` is refused
/// ([`RunError::DistortionAware`]) before any image is read: that pass
/// needs a calibrated lens, which only a dataset run
/// ([`DatasetRun`](super::DatasetRun)) has.
pub fn build_single_cam_handeye_input(
    spec: &DatasetSpec,
    base_dir: &Path,
    detection: Detection<'_>,
    control: &RunControl,
) -> Result<HandeyeRunResult, RunError> {
    super::refuse_distortion_aware(spec.detector.as_ref(), "build_single_cam_handeye_input")?;
    build_single_cam_handeye_input_with(
        spec,
        base_dir,
        detection,
        control,
        &ConvertOptions::default(),
    )
}

/// [`build_single_cam_handeye_input`], leaving out what `options` names. A
/// view left out drops its robot pose with it.
pub(crate) fn build_single_cam_handeye_input_with(
    spec: &DatasetSpec,
    base_dir: &Path,
    detection: Detection<'_>,
    control: &RunControl,
    options: &ConvertOptions,
) -> Result<HandeyeRunResult, RunError> {
    // Same gate ordering as the other converters: topology + target +
    // validation + pairing config before any filesystem access.
    if spec.topology != ProblemKind::SingleCamHandeye {
        return Err(RunError::UnsupportedTopology {
            topology: spec.topology,
        });
    }
    let detector_config = target_to_detector_config(spec)?;
    validate(spec)?;

    require_pose_pairing(spec)?;

    // The validator enforces exactly one camera and the presence of
    // robot_poses + pose_convention for this topology.
    let camera = spec
        .cameras
        .first()
        .expect("validate guarantees exactly one camera for SingleCamHandeye");
    let images = expand_camera_images(camera, base_dir)?;
    if images.is_empty() {
        return Err(RunError::EmptyImageMatch {
            camera_id: camera.id.clone(),
            pattern: pattern_repr(&camera.images),
            base: base_dir.to_path_buf(),
        });
    }

    // Reuse the multi-camera pairing machinery with a single camera:
    // it produces one token per image (index or filename token), which
    // is exactly what pose matching needs.
    let pairing = spec
        .pose_pairing
        .as_ref()
        .expect("checked above; pose_pairing is present");
    let paired = pair_views(
        std::slice::from_ref(&images),
        std::slice::from_ref(&camera.id),
        pairing,
    )?;
    let total_views = paired.paths.len();

    let poses = load_manifest_robot_poses(spec, base_dir)?;

    let roi = camera.roi_xywh;
    let filter = ViewFilter::for_spec(spec)?;

    let mut rejected: Vec<RejectedDetection> = Vec::new();
    let mut kept_obs = Vec::new();
    let mut kept_tokens: Vec<String> = Vec::new();
    let mut view_paths: Vec<PathBuf> = Vec::new();
    let mut progress = ImageProgress::targets(control, paired.paths.len());
    for (paths, token) in paired.paths.iter().zip(&paired.tokens) {
        let path = paths[0]
            .as_ref()
            .expect("single-camera pairing never produces gap slots");
        if options.excludes(0, path) {
            progress.skip();
            rejected.push(RejectedDetection {
                camera: 0,
                path: path.clone(),
                reason: RejectReason::Excluded,
            });
            continue;
        }
        let (mut features, _cache_hit) = progress
            .read(|| detect_features(&detector_config, roi, path, detection, options.lens(0)))?;
        let mut screened = filter.check(&features);
        if screened.is_ok()
            && let Some(keep) = options.kept_features(0, path, &features)
        {
            features = kept(&features, &keep);
            screened = filter.check_masked(&features);
        }
        if let Err(reason) = screened {
            // Drop the view (still counted in total_views, keeping
            // by_index pose alignment).
            rejected.push(RejectedDetection {
                camera: 0,
                path: path.clone(),
                reason,
            });
            continue;
        }
        kept_obs.push(features_to_obs(&features));
        kept_tokens.push(token.clone());
        view_paths.push(path.clone());
    }

    if kept_obs.is_empty() {
        return Err(no_usable_views(spec, 0, &rejected, total_views));
    }

    let matched = match_poses_to_tokens(&kept_tokens, &poses, spec, total_views)?;
    let views: Vec<View<RobotPoseMeta>> = kept_obs
        .into_iter()
        .zip(matched)
        .map(|(obs, base_se3_gripper)| View::new(obs, RobotPoseMeta::new(base_se3_gripper)))
        .collect();

    let usable_views = views.len();
    let input = SingleCamHandeyeInput::new(views).map_err(|e| RunError::AskUser {
        field: "cameras[0].images".into(),
        prompt: format!("hand-eye input rejected: {e}"),
        suggestions: vec![],
    })?;

    Ok(HandeyeRunResult {
        input,
        view_paths,
        usable_views,
        total_views,
        rejected,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset_runner::RejectReason;
    use std::io::Write;
    use vision_calibration_dataset::{
        CameraSource, ImagePattern, PoseColumnMap, PoseConvention, PosePairing, RobotPoseFormat,
        RobotPoseSource, RotationFormat, TargetSpec, TransformConvention, TranslationUnits,
    };
    use vision_calibration_detect::DetectionCache;
    use vision_calibration_detect::{CacheKey, CachedFeatures, Feature, FsDetectionCache};

    fn grid_features(n: usize) -> Vec<Feature> {
        (0..n)
            .map(|i| {
                Feature::new(
                    [100.0 + 10.0 * i as f64, 200.0 + 5.0 * i as f64],
                    [0.025 * i as f64, 0.0, 0.0],
                )
            })
            .collect()
    }

    /// Every corner of the 9-row × 6-column test board, `(u, v)` with
    /// `u < cols` and `v < rows` minus any in `missing` — a detection that
    /// spans the whole board as declared.
    fn board_features_without(missing: &[(u32, u32)]) -> Vec<Feature> {
        (0..9u32)
            .flat_map(|v| (0..6u32).map(move |u| (u, v)))
            .filter(|uv| !missing.contains(uv))
            .map(|(u, v)| {
                Feature::new(
                    [100.0 + 40.0 * f64::from(u), 50.0 + 40.0 * f64::from(v)],
                    [0.025 * f64::from(u), 0.025 * f64::from(v), 0.0],
                )
            })
            .collect()
    }

    fn board_features() -> Vec<Feature> {
        board_features_without(&[])
    }

    fn detector_config() -> vision_calibration_detect::DetectorConfig {
        vision_calibration_detect::DetectorConfig::Chessboard(
            vision_calibration_detect::ChessboardConfig::new(9, 6, 0.025),
        )
    }

    /// Write a dummy "image" file and pre-seed the cache for it, so the
    /// runner takes the cache-hit path and never decodes the bytes.
    fn seed_image(
        dir: &Path,
        cache: &FsDetectionCache,
        rel_path: &str,
        features: Vec<Feature>,
    ) -> PathBuf {
        let path = dir.join(rel_path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let bytes = rel_path.as_bytes();
        let mut f = std::fs::File::create(&path).unwrap();
        f.write_all(bytes).unwrap();
        let key = CacheKey::for_detection(bytes, &detector_config(), None);
        cache.put(&key, &CachedFeatures::new(features)).unwrap();
        path
    }

    fn handeye_spec(dir: &Path, image_paths: &[&str], pose_lines: &str) -> DatasetSpec {
        let pose_path = dir.join("poses.txt");
        std::fs::write(&pose_path, pose_lines).unwrap();
        let mut spec = DatasetSpec::new(
            vec![CameraSource::new(
                "cam0",
                ImagePattern::List {
                    paths: image_paths.iter().map(PathBuf::from).collect(),
                },
            )],
            TargetSpec::chessboard(9, 6, 0.025),
            ProblemKind::SingleCamHandeye,
        );
        spec.robot_poses = Some(RobotPoseSource::new(
            PathBuf::from("poses.txt"),
            RobotPoseFormat::Rowmajor4x4,
        ));
        spec.pose_pairing = Some(PosePairing::ByIndex);
        spec.pose_convention = Some(PoseConvention::new(
            TransformConvention::TBaseTcp,
            RotationFormat::Matrix4x4RowMajor,
            TranslationUnits::M,
        ));
        spec
    }

    fn identity_pose_line(tx: f64) -> String {
        format!("1 0 0 {tx}  0 1 0 0  0 0 1 0  0 0 0 1\n")
    }

    #[test]
    fn by_index_builds_input_with_poses() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = FsDetectionCache::new(tmp.path().join("cache"));
        for view in 0..3 {
            seed_image(
                tmp.path(),
                &cache,
                &format!("img_{view}.png"),
                board_features(),
            );
        }
        let poses: String = (0..3)
            .map(|i| identity_pose_line((i + 1) as f64 / 10.0))
            .collect();
        let spec = handeye_spec(tmp.path(), &["img_0.png", "img_1.png", "img_2.png"], &poses);
        let result = build_single_cam_handeye_input(
            &spec,
            tmp.path(),
            Detection::Cached(&cache),
            &RunControl::default(),
        )
        .unwrap();
        assert_eq!(result.input.num_views(), 3);
        assert_eq!((result.usable_views, result.total_views), (3, 3));
        let xs: Vec<f64> = result
            .input
            .views
            .iter()
            .map(|v| v.meta.base_se3_gripper.translation.x)
            .collect();
        assert_eq!(xs, vec![0.1, 0.2, 0.3]);
        assert!(result.view_paths[2].ends_with("img_2.png"));
    }

    /// An excluded view is left out unread, as a rejected one is, and its
    /// robot pose goes with it: the input equals the run whose detection of
    /// the view was rejected.
    #[test]
    fn an_excluded_view_drops_its_robot_pose_like_a_rejected_one() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = FsDetectionCache::new(tmp.path().join("cache"));
        for view in [0, 2, 3] {
            seed_image(
                tmp.path(),
                &cache,
                &format!("img_{view}.png"),
                board_features(),
            );
        }
        let poses: String = (0..4)
            .map(|i| identity_pose_line((i + 1) as f64 / 10.0))
            .collect();
        let images = ["img_0.png", "img_1.png", "img_2.png", "img_3.png"];
        let spec = handeye_spec(tmp.path(), &images, &poses);
        // View 1's image is no image and the cache has no detection of it:
        // reading it would fail.
        std::fs::write(tmp.path().join("img_1.png"), b"not an image").unwrap();
        let mut options = ConvertOptions::default();
        options.exclude_slot(0, &tmp.path().join("img_1.png"));
        let excluded = build_single_cam_handeye_input_with(
            &spec,
            tmp.path(),
            Detection::Cached(&cache),
            &RunControl::default(),
            &options,
        )
        .unwrap();

        seed_image(tmp.path(), &cache, "img_1.png", grid_features(3));
        let rejected = build_single_cam_handeye_input(
            &spec,
            tmp.path(),
            Detection::Cached(&cache),
            &RunControl::default(),
        )
        .unwrap();

        let xs: Vec<f64> = excluded
            .input
            .views
            .iter()
            .map(|v| v.meta.base_se3_gripper.translation.x)
            .collect();
        assert_eq!(xs, vec![0.1, 0.3, 0.4]);
        assert_eq!(
            format!("{:?}", excluded.input),
            format!("{:?}", rejected.input)
        );
        assert_eq!(excluded.view_paths, rejected.view_paths);
        assert_eq!(
            (excluded.usable_views, excluded.total_views),
            (rejected.usable_views, rejected.total_views)
        );
        assert_eq!(excluded.rejected.len(), 1);
        assert_eq!(excluded.rejected[0].reason, RejectReason::Excluded);
        assert_eq!(excluded.rejected[0].path, rejected.rejected[0].path);
    }

    #[test]
    fn weak_view_dropped_but_pose_alignment_kept() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = FsDetectionCache::new(tmp.path().join("cache"));
        seed_image(tmp.path(), &cache, "img_0.png", board_features());
        // Middle view: too few features → dropped.
        seed_image(tmp.path(), &cache, "img_1.png", grid_features(3));
        seed_image(tmp.path(), &cache, "img_2.png", board_features());
        let poses: String = (0..3)
            .map(|i| identity_pose_line((i + 1) as f64 / 10.0))
            .collect();
        let spec = handeye_spec(tmp.path(), &["img_0.png", "img_1.png", "img_2.png"], &poses);
        let result = build_single_cam_handeye_input(
            &spec,
            tmp.path(),
            Detection::Cached(&cache),
            &RunControl::default(),
        )
        .unwrap();
        assert_eq!((result.usable_views, result.total_views), (2, 3));
        // The surviving views must keep poses 0 and 2 — not 0 and 1.
        let xs: Vec<f64> = result
            .input
            .views
            .iter()
            .map(|v| v.meta.base_se3_gripper.translation.x)
            .collect();
        assert_eq!(xs, vec![0.1, 0.3]);
    }

    #[test]
    fn partial_chessboard_dropped_and_counted_with_pose_alignment_kept() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = FsDetectionCache::new(tmp.path().join("cache"));
        seed_image(tmp.path(), &cache, "img_0.png", board_features());
        // Middle view: the left-most column is out of view, so the
        // detection's own top-left corner is the board's second column.
        let left_column: Vec<(u32, u32)> = (0..9).map(|v| (0, v)).collect();
        seed_image(
            tmp.path(),
            &cache,
            "img_1.png",
            board_features_without(&left_column),
        );
        // Last view: a few interior corners missed, every edge still seen.
        seed_image(
            tmp.path(),
            &cache,
            "img_2.png",
            board_features_without(&[(2, 3), (3, 3)]),
        );
        let poses: String = (0..3)
            .map(|i| identity_pose_line((i + 1) as f64 / 10.0))
            .collect();
        let spec = handeye_spec(tmp.path(), &["img_0.png", "img_1.png", "img_2.png"], &poses);
        let result = build_single_cam_handeye_input(
            &spec,
            tmp.path(),
            Detection::Cached(&cache),
            &RunControl::default(),
        )
        .unwrap();
        assert_eq!((result.usable_views, result.total_views), (2, 3));
        assert_eq!(result.rejected.len(), 1);
        assert_eq!(result.rejected[0].reason, RejectReason::PartialChessboard);
        assert!(result.rejected[0].path.ends_with("img_1.png"));
        let xs: Vec<f64> = result
            .input
            .views
            .iter()
            .map(|v| v.meta.base_se3_gripper.translation.x)
            .collect();
        assert_eq!(xs, vec![0.1, 0.3]);
    }

    #[test]
    fn only_partial_chessboards_is_a_typed_error_before_the_solve() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = FsDetectionCache::new(tmp.path().join("cache"));
        let bottom_row: Vec<(u32, u32)> = (0..6).map(|u| (u, 8)).collect();
        seed_image(
            tmp.path(),
            &cache,
            "img_0.png",
            board_features_without(&bottom_row),
        );
        seed_image(tmp.path(), &cache, "img_1.png", grid_features(3));
        let poses: String = (0..2).map(|i| identity_pose_line(f64::from(i))).collect();
        let spec = handeye_spec(tmp.path(), &["img_0.png", "img_1.png"], &poses);
        let err = build_single_cam_handeye_input(
            &spec,
            tmp.path(),
            Detection::Cached(&cache),
            &RunControl::default(),
        )
        .unwrap_err();
        match err {
            RunError::NoWholeChessboardViews {
                camera_id,
                partial,
                turned,
                ambiguous,
                total,
            } => assert_eq!(
                (camera_id.as_str(), partial, turned, ambiguous, total),
                ("cam0", 1, 0, 0, 2)
            ),
            other => panic!("expected NoWholeChessboardViews, got {other:?}"),
        }
    }

    #[test]
    fn pose_count_mismatch_is_actionable() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = FsDetectionCache::new(tmp.path().join("cache"));
        seed_image(tmp.path(), &cache, "img_0.png", board_features());
        seed_image(tmp.path(), &cache, "img_1.png", board_features());
        let spec = handeye_spec(
            tmp.path(),
            &["img_0.png", "img_1.png"],
            &identity_pose_line(0.1),
        );
        let err = build_single_cam_handeye_input(
            &spec,
            tmp.path(),
            Detection::Cached(&cache),
            &RunControl::default(),
        )
        .unwrap_err();
        match err {
            RunError::PoseCountMismatch { poses, views } => assert_eq!((poses, views), (1, 2)),
            other => panic!("expected PoseCountMismatch, got {other:?}"),
        }
    }

    #[test]
    fn wrong_topology_rejected() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = FsDetectionCache::new(tmp.path().join("cache"));
        let mut spec = handeye_spec(tmp.path(), &["a.png"], &identity_pose_line(0.1));
        spec.topology = ProblemKind::PlanarIntrinsics;
        let err = build_single_cam_handeye_input(
            &spec,
            tmp.path(),
            Detection::Cached(&cache),
            &RunControl::default(),
        )
        .unwrap_err();
        assert!(matches!(err, RunError::UnsupportedTopology { .. }));
    }

    #[test]
    fn missing_pose_pairing_asks_user() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = FsDetectionCache::new(tmp.path().join("cache"));
        let mut spec = handeye_spec(tmp.path(), &["a.png"], &identity_pose_line(0.1));
        spec.pose_pairing = None;
        let err = build_single_cam_handeye_input(
            &spec,
            tmp.path(),
            Detection::Cached(&cache),
            &RunControl::default(),
        )
        .unwrap_err();
        match err {
            RunError::AskUser { field, .. } => assert_eq!(field, "pose_pairing"),
            other => panic!("expected AskUser, got {other:?}"),
        }
    }

    #[test]
    fn token_pairing_matches_poses_by_id() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = FsDetectionCache::new(tmp.path().join("cache"));
        seed_image(tmp.path(), &cache, "img_0.png", board_features());
        seed_image(tmp.path(), &cache, "img_1.png", board_features());
        // CSV with pose ids deliberately out of file order.
        let csv = "view,tx,ty,tz,qx,qy,qz,qw\n\
                   1,0.2,0,0,0,0,0,1\n\
                   0,0.1,0,0,0,0,0,1";
        let mut spec = handeye_spec(tmp.path(), &["img_0.png", "img_1.png"], "");
        std::fs::write(tmp.path().join("poses.csv"), csv).unwrap();
        spec.robot_poses = Some({
            let mut value = RobotPoseSource::new(PathBuf::from("poses.csv"), RobotPoseFormat::Csv);
            value.columns = Some({
                let mut value = PoseColumnMap::new(
                    "tx",
                    "ty",
                    "tz",
                    vec!["qx".into(), "qy".into(), "qz".into(), "qw".into()],
                );
                value.pose_id = Some("view".into());
                value
            });
            value
        });
        spec.pose_convention = Some(PoseConvention::new(
            TransformConvention::TBaseTcp,
            RotationFormat::QuatXyzw,
            TranslationUnits::M,
        ));
        spec.pose_pairing = Some(PosePairing::SharedFilenameToken {
            regex: r"^img_(?<view>\d+)\.png$".into(),
            group: "view".into(),
        });
        let result = build_single_cam_handeye_input(
            &spec,
            tmp.path(),
            Detection::Cached(&cache),
            &RunControl::default(),
        )
        .unwrap();
        let xs: Vec<f64> = result
            .input
            .views
            .iter()
            .map(|v| v.meta.base_se3_gripper.translation.x)
            .collect();
        assert_eq!(xs, vec![0.1, 0.2]);
    }
}
