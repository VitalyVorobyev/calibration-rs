//! Exact snaps of the synthetic ring rig, errors of a known size put into its
//! calibration, and the error bars against the scatter over noise.

use nalgebra::{Translation3, UnitQuaternion};
use vision_calibration_core::{PointBlur, PointCovariance};
use vision_calibration_dataset::LaserScatter;

use super::super::laser_snap::test_rig::{CAMERAS, Rig as RingRig, glass, move_sheet};
use super::super::{LaserSnap, laser_snap};
use super::*;
use crate::rig_extrinsics::RigExtrinsicsExport;
use crate::rig_laserline_device::RigLaserlineDeviceExport;

/// A square grid of `n` × `n` points, 5 mm apart, about `middle`, metres.
fn grid(n: usize, middle: [f64; 2]) -> Vec<Pt3> {
    let at = |i: usize| 0.005 * (i as f64 - 0.5 * (n - 1) as f64);
    (0..n * n)
        .map(|i| Pt3::new(middle[0] + at(i % n), middle[1] + at(i / n), 0.0))
        .collect()
}

/// What a camera sees of `points` with the target at `rig_se3_target`.
fn seen(
    export: &RigLaserlineDeviceExport,
    camera: usize,
    rig_se3_target: &Iso3,
    points: &[Pt3],
) -> CorrespondenceView {
    let model = export.cameras[camera].build().unwrap();
    let cam_se3_target = export.cam_se3_rig[camera] * rig_se3_target;
    let pixels = points
        .iter()
        .map(|p| {
            let exit = export
                .target_cover
                .map_or(*p, |c| c.exit_point_in_view(&cam_se3_target, p));
            model.project_point(&(cam_se3_target * exit)).unwrap()
        })
        .collect();
    CorrespondenceView::new(points.to_vec(), pixels).unwrap()
}

/// An exact snap at a pose the calibration does not have: every camera sees
/// the same 81 points.
fn exact_snap(export: &RigLaserlineDeviceExport, pose: &Iso3) -> RigViewObs {
    let points = grid(9, [0.002, -0.004]);
    let view = |camera| Some(seen(export, camera, pose, &points));
    RigViewObs::new((0..CAMERAS).map(view).collect())
}

/// A pose of the target, its frame's `z` axis away from the cameras or, when
/// `turned`, toward them.
fn pose(turned: bool) -> Iso3 {
    let over = if turned { std::f64::consts::PI } else { 0.0 };
    Iso3::from_parts(
        Translation3::new(0.004, -0.003, 0.207),
        UnitQuaternion::from_euler_angles(0.12, -0.2, 0.7)
            * UnitQuaternion::from_euler_angles(over, 0.0, 0.0),
    )
}

fn covered(cover: bool) -> RigLaserlineDeviceExport {
    RingRig {
        cover: cover.then(|| (glass(), LaserScatter::Pattern)),
        views: 1,
        ..RingRig::default()
    }
    .export()
}

fn check(export: &RigLaserlineDeviceExport, snap: &RigViewObs) -> SnapCheck {
    check_snap(export, snap, None, &SnapCheckOptions::default()).unwrap()
}

/// `(height, σ, in plane, σ)` of a camera, metres.
fn measured(camera: &SnapCamera) -> (f64, f64, f64, f64) {
    match camera.offset {
        CameraOffset::Measured {
            height_m,
            height_sigma_m,
            in_plane_m,
            in_plane_sigma_m,
            ..
        } => (height_m, height_sigma_m, in_plane_m, in_plane_sigma_m),
        ref other => panic!("camera {}: {other:?}", camera.camera),
    }
}

fn reason(camera: &SnapCamera) -> NoOffset {
    match camera.offset {
        CameraOffset::NotAvailable { reason } => reason,
        ref other => panic!("camera {}: {other:?}", camera.camera),
    }
}

/// `export` with camera `camera` moved in the rig by `cam_se3_cam`.
fn move_camera(export: &mut RigLaserlineDeviceExport, camera: usize, moved: Iso3) {
    export.cam_se3_rig[camera] = moved * export.cam_se3_rig[camera];
}

fn motion(rotation: [f64; 3], translation: [f64; 3]) -> Iso3 {
    Iso3::from_parts(
        Translation3::from(Vector3::from(translation)),
        UnitQuaternion::from_scaled_axis(Vector3::from(rotation)),
    )
}

/// SplitMix64 with Box-Muller.
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn gauss(&mut self) -> f64 {
        let radius = (-2.0 * self.uniform().max(1e-300).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.uniform()).cos()
    }

    fn noisy(&mut self, snap: &RigViewObs, sigma_px: f64) -> RigViewObs {
        let mut snap = snap.clone();
        for p in snap
            .cameras
            .iter_mut()
            .flatten()
            .flat_map(|v| &mut v.points_2d)
        {
            p.x += sigma_px * self.gauss();
            p.y += sigma_px * self.gauss();
        }
        snap
    }
}

/// An exact calibration has no offset, whether the target is covered or
/// turned over, and the pose comes back.
#[test]
fn an_exact_snap_has_no_offset() {
    for cover in [false, true] {
        for turned in [false, true] {
            let export = covered(cover);
            let truth = pose(turned);
            let result = check(&export, &exact_snap(&export, &truth));
            let error = result.rig_se3_target.inverse() * truth;
            assert!(error.translation.vector.norm() < 1e-9, "{error}");
            assert!(error.rotation.angle() < 1e-8, "{error}");
            assert_eq!(result.reprojection.count, 81 * CAMERAS);
            assert!(result.reprojection.max < 1e-5, "{:?}", result.reprojection);
            assert_eq!(result.cameras.len(), CAMERAS);
            for (index, camera) in result.cameras.iter().enumerate() {
                assert_eq!((camera.camera, camera.features), (index, 81));
                assert_eq!(camera.outliers, 0);
                let (height, height_sigma, in_plane, in_plane_sigma) = measured(camera);
                assert!(height.abs() < 1e-9 && in_plane < 1e-9, "{camera:?}");
                assert!(height_sigma < 1e-9 && in_plane_sigma < 1e-9, "{camera:?}");
            }
            assert!(result.lines.is_empty() && result.crossings.is_empty());
        }
    }
}

/// A camera whose place in the calibration is wrong by a known motion. Its
/// own pose of the target is off by exactly that motion, and the difference
/// of its offset from another camera's is what the motion does to the target.
/// The shared pose follows the moved camera a little, by up to about a quarter
/// here, so the camera's own offset is smaller than its motion.
#[test]
fn a_moved_camera_is_reported_at_its_size() {
    const MOVED: usize = 2;
    let motions = [
        ("turned 0.5 mrad", motion([5e-4, 0.0, 0.0], [0.0; 3])),
        ("0.1 mm sideways", motion([0.0; 3], [1e-4, 0.0, 0.0])),
        ("0.2 mm along its axis", motion([0.0; 3], [0.0, 0.0, 2e-4])),
    ];
    for cover in [false, true] {
        for turned in [false, true] {
            for (what, moved) in &motions {
                let truth = pose(turned);
                let mut export = covered(cover);
                let snap = exact_snap(&export, &truth);
                move_camera(&mut export, MOVED, *moved);
                let result = check(&export, &snap);

                let own =
                    export.cam_se3_rig[MOVED].inverse() * covered(cover).cam_se3_rig[MOVED] * truth;
                let centre = Pt3::new(0.002, -0.004, 0.0);
                let by = truth.rotation.inverse() * (own * centre - truth * centre);
                let toward_camera = if turned { 1.0 } else { -1.0 };

                let camera = &result.cameras[MOVED];
                let CameraOffset::Measured { rig_se3_target, .. } = &camera.offset else {
                    panic!("{camera:?}");
                };
                let error = rig_se3_target.inverse() * own;
                assert!(error.translation.vector.norm() < 1e-8, "{what}: {error}");
                assert_eq!(camera.outliers, 0, "{what}");

                let (height, _, in_plane, _) = measured(camera);
                let height_moved = by.z * toward_camera;
                let mut others = 0.0;
                for other in result.cameras.iter().filter(|c| c.camera != MOVED) {
                    let (h, _, _, _) = measured(other);
                    assert!((height - h - height_moved).abs() < 2e-7, "{what}: {h}");
                    others += h / (CAMERAS - 1) as f64;
                }
                let size = by.norm();
                let offset = height.hypot(in_plane);
                assert!(
                    (0.7..1.01).contains(&(offset / size)),
                    "{what}, cover {cover}: {offset} of {size}"
                );
                assert!(others.abs() < 0.3 * size, "{what}: {others}");
            }
        }
    }
}

/// A focal length that is off is a height.
#[test]
fn a_wrong_focal_length_is_reported_as_height() {
    let truth = pose(false);
    let mut export = covered(false);
    let snap = exact_snap(&export, &truth);
    export.cameras[0].intrinsics.fx *= 1.001;
    export.cameras[0].intrinsics.fy *= 1.001;
    let result = check(&export, &snap);
    let (height, _, _, _) = measured(&result.cameras[0]);
    // 0.1 % of the 0.25 m to the target, along the camera's axis, which is
    // about 35° from the target's normal; toward a farther target.
    assert!((-0.26e-3..-0.1e-3).contains(&height), "{height}");
    for other in &result.cameras[1..] {
        assert!(measured(other).0.abs() < 0.3 * height.abs());
    }
}

/// A rig calibrated with a target whose size was stated 0.1 % too large is
/// 0.1 % too large. The target itself, its true size known, shows it.
#[test]
fn a_wrong_scale_shows_on_a_target_of_known_size() {
    let truth = pose(false);
    let mut export = covered(false);
    let snap = exact_snap(&export, &truth);
    for cam_se3_rig in &mut export.cam_se3_rig {
        cam_se3_rig.translation.vector *= 1.001;
    }
    let result = check(&export, &snap);
    let largest = |result: &SnapCheck| {
        let offset = |c| {
            let (height, _, in_plane, _) = measured(c);
            height.hypot(in_plane)
        };
        result.cameras.iter().map(offset).fold(0.0, f64::max)
    };
    assert!(largest(&result) > 5e-5, "{}", largest(&result));

    // The target it was calibrated with, its size stated as then, does not.
    let mut same = snap;
    for p in same
        .cameras
        .iter_mut()
        .flatten()
        .flat_map(|v| &mut v.points_3d)
    {
        p.coords *= 1.001;
    }
    assert!(largest(&check(&export, &same)) < 1e-9);
}

/// Leaving out a cover that is there turns into an offset, since each
/// camera sees it at another angle.
#[test]
fn the_cover_of_the_export_counts() {
    let mut export = covered(true);
    let truth = pose(false);
    let snap = exact_snap(&export, &truth);
    export.target_cover = None;
    export.laser_scatter = None;
    let result = check(&export, &snap);
    let shift = result.rig_se3_target.inverse() * truth;
    assert!(shift.translation.vector.norm() > 1e-4, "{shift}");
    assert!(result.reprojection.rms > 0.01, "{:?}", result.reprojection);
}

/// What cannot be compared says so; the other cameras are compared.
#[test]
fn cameras_that_cannot_be_compared_say_why() {
    let export = covered(false);
    let truth = pose(false);
    let mut snap = exact_snap(&export, &truth);
    snap.cameras[1] = None;
    snap.cameras[3] = Some(seen(&export, 3, &truth, &grid(3, [0.0, 0.0])));
    let line: Vec<Pt3> = (0..12)
        .map(|i| Pt3::new(0.003 * f64::from(i), 0.001, 0.0))
        .collect();
    snap.cameras[5] = Some(seen(&export, 5, &truth, &line));
    let result = check(&export, &snap);

    let camera = &result.cameras[1];
    assert_eq!((camera.features, camera.outliers), (0, 0));
    assert_eq!(camera.reprojection, None);
    assert_eq!(reason(camera), NoOffset::TooFewFeatures);
    let camera = &result.cameras[3];
    assert_eq!(camera.features, 9);
    assert_eq!(camera.reprojection.unwrap().count, 9);
    assert_eq!(reason(camera), NoOffset::TooFewFeatures);
    let camera = &result.cameras[5];
    assert_eq!(camera.reprojection.unwrap().count, 12);
    assert_eq!(reason(camera), NoOffset::UndeterminedPose);
    assert_eq!(result.reprojection.count, 3 * 81);
    for index in [0, 2, 4] {
        assert!(measured(&result.cameras[index]).0.abs() < 1e-9);
    }

    // Nine features are enough when the options say so.
    let options = SnapCheckOptions::new(9, CrossingOptions::default());
    let result = check_snap(&export, &snap, None, &options).unwrap();
    measured(&result.cameras[3]);

    // One camera agrees with itself: no zero is reported.
    snap.cameras[1..].fill(None);
    let result = check(&export, &snap);
    assert_eq!(reason(&result.cameras[0]), NoOffset::OnlyCamera);
    assert_eq!(result.reprojection.count, 81);
}

/// Bad detections are left out, whatever their share up to a fifth, and do
/// not move the offsets; an error of the calibration is not one.
#[test]
fn bad_detections_are_left_out() {
    let mut export = covered(true);
    let clean = Rng(3).noisy(&exact_snap(&export, &pose(false)), 0.05);
    move_camera(&mut export, 4, motion([0.02, 0.0, 0.0], [0.0; 3]));
    let expected = check(&export, &clean);
    assert!(expected.cameras.iter().all(|c| c.outliers == 0));
    assert!(expected.reprojection.max > 10.0, "a gross error");
    for bad in [1, 4, 16] {
        let mut snap = clean.clone();
        let points = &mut snap.cameras[1].as_mut().unwrap().points_2d;
        for i in 0..bad {
            points[(7 * i) % 81].x += 1.5 + i as f64;
        }
        let result = check(&export, &snap);
        assert_eq!(result.cameras[1].outliers, bad);
        assert_eq!(result.cameras[1].features, 81);
        for (camera, clean) in result.cameras.iter().zip(&expected.cameras) {
            let (height, sigma, in_plane, _) = measured(camera);
            let (clean_height, _, clean_in_plane, _) = measured(clean);
            assert!(camera.outliers == 0 || camera.camera == 1);
            let moved = (height - clean_height).hypot(in_plane - clean_in_plane);
            // Fewer features, other noise.
            assert!(moved < 3.0 * sigma.max(4e-6), "{bad} {camera:?} {clean:?}");
        }
    }
}

/// The blur shifts of the export move the predictions.
#[test]
fn the_blur_shifts_of_the_export_count() {
    let source = covered(false);
    let truth = pose(false);
    let mut snap = exact_snap(&source, &truth);
    let shift = |camera: usize| BlurShift::new(0.2 * camera as f64 - 0.5, 0.3).unwrap();
    for (camera, view) in snap.cameras.iter_mut().enumerate() {
        let view = view.as_mut().unwrap();
        let sigma = |i: usize| 1.0 + 0.02 * (i % 17) as f64;
        for (i, p) in view.points_2d.iter_mut().enumerate() {
            let [du, dv] = shift(camera).shift_px(sigma(i));
            p.x += du;
            p.y += dv;
        }
        let blur = (0..view.len())
            .map(|i| {
                let s = sigma(i).powi(2);
                Some(PointBlur::new([s, 0.0, s], [[0.0; 3]; 3]).unwrap())
            })
            .collect();
        *view = view.clone().with_blur(blur).unwrap();
    }
    let mut export: RigExtrinsicsExport = serde_json::from_value(serde_json::json!({
        "kind": "rig_extrinsics",
        "schema_version": 1,
        "cameras": source.cameras,
        "cam_se3_rig": source.cam_se3_rig,
        "rig_se3_target": [],
        "mean_reproj_error": 0.0,
        "per_cam_reproj_errors": [],
    }))
    .unwrap();
    let options = SnapCheckOptions::default();
    let highest = |export: &RigExtrinsicsExport| {
        let result = check_snap(export, &snap, None, &options).unwrap();
        let heights = result.cameras.iter().map(|c| measured(c).0.abs());
        heights.fold(0.0, f64::max)
    };
    assert!(highest(&export) > 1e-5);
    export.blur_shifts = Some((0..CAMERAS).map(shift).collect());
    assert!(highest(&export) < 1e-9);

    let err = check_snap(&export, &exact_snap(&source, &truth), None, &options).unwrap_err();
    assert!(matches!(err, Error::MissingBlur { camera: 0, .. }), "{err}");
}

/// The laser part is that of `laser_snap`: on a view of the calibration
/// whose pose the features give back, the same lines and crossings.
#[test]
fn the_lasers_measure_as_in_laser_snap() {
    for (cover, bend_rad) in [
        (None, 0.0),
        (Some((glass(), LaserScatter::CoverTop)), 0.0),
        (Some((glass(), LaserScatter::Pattern)), 0.004),
    ] {
        let mut export = RingRig {
            cover,
            bend_rad,
            views: 2,
            ..RingRig::default()
        }
        .export();
        move_sheet(&mut export, 1, 30e-6);
        for view in 0..2 {
            let expected: LaserSnap =
                laser_snap(&export, view, &CrossingOptions::default()).unwrap();
            let mut pixels: Vec<Option<Vec<Pt2>>> = vec![None; CAMERAS];
            for r in &export.diagnostics.per_feature_residuals.laser {
                if r.view == view {
                    pixels[r.camera]
                        .get_or_insert_default()
                        .push(r.observed_px.into());
                }
            }
            let snap = exact_snap(&export, &export.rig_se3_target[view]);
            let options = SnapCheckOptions::default();
            let result = check_snap(&export, &snap, Some(&pixels), &options).unwrap();
            assert_eq!(result.lines.len(), CAMERAS);
            for (line, expected) in result.lines.iter().zip(&expected.lines) {
                assert_eq!(line.camera, expected.camera);
                assert_eq!(line.pixels, expected.pixels);
                for (h, e) in line.height_m.iter().zip(&expected.height_m) {
                    assert!((h - e).abs() < 1e-9, "{h} {e}");
                }
            }
            assert_eq!(result.crossings.len(), 12);
            for (c, e) in result.crossings.iter().zip(&expected.crossings) {
                assert_eq!(c.cameras, e.cameras);
                assert!((c.distance_m - e.distance_m).abs() < 1e-9, "{c:?} {e:?}");
                assert!((c.mirror_angle_deg.unwrap() - e.mirror_angle_deg.unwrap()).abs() < 1e-4);
            }
            assert!(result.crossings.iter().any(|c| c.distance_m.abs() > 2e-5));

            // A camera without a line, and one line for a camera that does not
            // see the target.
            let mut some = snap.clone();
            some.cameras[0] = None;
            pixels[3] = None;
            let result = check_snap(&export, &some, Some(&pixels), &options).unwrap();
            let cameras: Vec<_> = result.lines.iter().map(|l| l.camera).collect();
            assert_eq!(cameras, [0, 1, 2, 4, 5]);
        }
    }
}

#[test]
fn what_cannot_be_checked_is_a_typed_error() {
    let export = covered(false);
    let truth = pose(false);
    let snap = exact_snap(&export, &truth);
    let options = SnapCheckOptions::default();
    let invalid = |err: Error, says: &str| {
        assert!(matches!(err, Error::InvalidInput { .. }), "{err:?}");
        assert!(err.to_string().contains(says), "{err}");
    };

    // No camera with enough features, or none that determine a pose.
    let few = |points: &[Pt3]| {
        let view = |camera| Some(seen(&export, camera, &truth, points));
        RigViewObs::new((0..CAMERAS).map(view).collect())
    };
    let err = check_snap(&export, &few(&grid(3, [0.0; 2])), None, &options).unwrap_err();
    assert!(
        matches!(err, Error::InsufficientData { need: 10, got: 9 }),
        "{err:?}"
    );
    let nothing = RigViewObs::new(vec![None; CAMERAS]);
    let err = check_snap(&export, &nothing, None, &options).unwrap_err();
    assert!(
        matches!(err, Error::InsufficientData { need: 10, got: 0 }),
        "{err:?}"
    );
    let line: Vec<Pt3> = (0..12)
        .map(|i| Pt3::new(0.003 * f64::from(i), 0.0, 0.0))
        .collect();
    let err = check_snap(&export, &few(&line), None, &options).unwrap_err();
    assert!(matches!(err, Error::Numerical(_)), "{err:?}");

    // One camera, laser pixels without sheets, and lists of the wrong length.
    let mut single = export.clone();
    single.cameras.truncate(1);
    let err = check_snap(&single, &snap, None, &options).unwrap_err();
    invalid(err, "the cameras of a rig");
    let rig: RigExtrinsicsExport = serde_json::from_value(serde_json::json!({
        "kind": "rig_extrinsics",
        "schema_version": 1,
        "cameras": export.cameras,
        "cam_se3_rig": export.cam_se3_rig,
        "rig_se3_target": [],
        "mean_reproj_error": 0.0,
        "per_cam_reproj_errors": [],
    }))
    .unwrap();
    check_snap(&rig, &snap, None, &options).unwrap();
    let dark = vec![None; CAMERAS];
    let err = check_snap(&rig, &snap, Some(&dark), &options).unwrap_err();
    invalid(err, "a rig_extrinsics result has no laser sheets");
    let err = check_snap(&export, &snap, Some(&dark[1..]), &options).unwrap_err();
    invalid(err, "laser_pixels has 5 entries");
    let short = RigViewObs::new(snap.cameras[1..].to_vec());
    let err = check_snap(&export, &short, None, &options).unwrap_err();
    invalid(err, "features has 5 entries");

    // Bad options and features.
    let err = check_snap(
        &export,
        &snap,
        None,
        &SnapCheckOptions::new(3, options.crossing),
    );
    invalid(err.unwrap_err(), "at least 4");
    let mut wide = options;
    wide.crossing.half_width_m = f64::NAN;
    invalid(
        check_snap(&export, &snap, None, &wide).unwrap_err(),
        "half_width_m",
    );
    let mut bad = snap.clone();
    bad.cameras[2].as_mut().unwrap().points_2d[5].y = f64::NAN;
    invalid(
        check_snap(&export, &bad, None, &options).unwrap_err(),
        "camera 2",
    );
    let mut mixed = snap;
    let view = mixed.cameras[0].take().unwrap();
    let cov = vec![PointCovariance::isotropic(0.1).unwrap(); view.len()];
    mixed.cameras[0] = Some(
        CorrespondenceView::new_with_covariances(view.points_3d, view.points_2d, cov).unwrap(),
    );
    let err = check_snap(&export, &mixed, None, &options).unwrap_err();
    assert!(matches!(err, Error::Core(_)), "{err:?}");
}

#[test]
fn a_check_and_the_options_round_trip_as_json() {
    let export = covered(true);
    let mut snap = Rng(5).noisy(&exact_snap(&export, &pose(true)), 0.05);
    snap.cameras[1] = None;
    let mut pixels: Vec<Option<Vec<Pt2>>> = vec![None; CAMERAS];
    for r in &export.diagnostics.per_feature_residuals.laser {
        pixels[r.camera]
            .get_or_insert_default()
            .push(r.observed_px.into());
    }
    let options = SnapCheckOptions::default();
    for pixels in [None, Some(&pixels[..])] {
        let result = check_snap(&export, &snap, pixels, &options).unwrap();
        let json = serde_json::to_value(&result).unwrap();
        assert_eq!(json.get("lines").is_some(), pixels.is_some());
        assert_eq!(
            json["cameras"][1]["offset"],
            serde_json::json!({"kind": "not_available", "reason": "too_few_features"})
        );
        assert_eq!(json["cameras"][0]["offset"]["kind"], "measured");
        let text = serde_json::to_string(&result).unwrap();
        assert_eq!(serde_json::from_str::<SnapCheck>(&text).unwrap(), result);
        // The same inputs give the same result.
        assert_eq!(
            check_snap(&export, &snap, pixels, &options).unwrap(),
            result
        );
    }
    let empty: SnapCheckOptions = serde_json::from_str("{}").unwrap();
    assert_eq!(empty, options);
    assert!(serde_json::from_str::<SnapCheckOptions>(r#"{"min": 5}"#).is_err());
}

/// The stated σ of the height and the root mean square length in the plane
/// against the scatter over noise: three cameras that see different parts of
/// the target, one of them few points, with a camera out of place, whose
/// error is not to enter the σ. With stated covariances, twice too large, the
/// σ come from the features' scatter all the same.
#[test]
fn sigma_is_the_scatter_over_noise() {
    const TRIALS: usize = 300;
    const NOISE_PX: f64 = 0.08;
    let truth = pose(false);
    let mut export = covered(true);
    let mut clean = RigViewObs::new(vec![None; CAMERAS]);
    for (camera, n, middle) in [
        (0, 9, [0.02, 0.0]),
        (2, 7, [-0.01, 0.02]),
        (4, 4, [0.0, -0.02]),
    ] {
        clean.cameras[camera] = Some(seen(&export, camera, &truth, &grid(n, middle)));
    }
    move_camera(&mut export, 2, motion([0.0, 5e-4, 0.0], [0.0; 3]));
    let expected: Vec<Vector3<f64>> = moved_centres(&check(&export, &clean));
    for stated in [false, true] {
        let mut rng = Rng(11);
        let mut sums = [[0.0; 4]; 3];
        for _ in 0..TRIALS {
            let mut snap = rng.noisy(&clean, NOISE_PX);
            if stated {
                for view in snap.cameras.iter_mut().flatten() {
                    let cov = vec![PointCovariance::isotropic(2.0 * NOISE_PX).unwrap(); view.len()];
                    let (p, q) = (view.points_3d.clone(), view.points_2d.clone());
                    *view = CorrespondenceView::new_with_covariances(p, q, cov).unwrap();
                }
            }
            let result = check(&export, &snap);
            let moved = moved_centres(&result);
            let mut compared = 0;
            for camera in result.cameras.iter().filter(|c| c.features > 0) {
                let (_, height_sigma, _, in_plane_sigma) = measured(camera);
                let error = moved[compared] - expected[compared];
                let sums = &mut sums[compared];
                sums[0] += error.z.powi(2);
                sums[1] += height_sigma.powi(2);
                sums[2] += error.xy().norm_squared();
                sums[3] += in_plane_sigma.powi(2);
                compared += 1;
            }
            assert_eq!(compared, 3);
        }
        for (camera, s) in sums.iter().enumerate() {
            let height = (s[1] / s[0]).sqrt();
            let in_plane = (s[3] / s[2]).sqrt();
            let scatter = (s[0] / TRIALS as f64).sqrt();
            println!("{camera} stated {stated}: {scatter:.2e} m, {height:.3} {in_plane:.3}");
            assert!((0.88..1.12).contains(&height), "{camera}: {height}");
            assert!((0.88..1.12).contains(&in_plane), "{camera}: {in_plane}");
        }
    }
}

/// Where each compared camera's own pose puts the centre of its features
/// against the shared one, target frame.
fn moved_centres(result: &SnapCheck) -> Vec<Vector3<f64>> {
    // The centres of the grids of `sigma_is_the_scatter_over_noise`.
    let centres = [[0.02, 0.0], [-0.01, 0.02], [0.0, -0.02]];
    let own = result.cameras.iter().filter_map(|c| match &c.offset {
        CameraOffset::Measured { rig_se3_target, .. } => Some(rig_se3_target),
        _ => None,
    });
    own.zip(centres)
        .map(|(own, [x, y])| {
            let centre = Pt3::new(x, y, 0.0);
            result.rig_se3_target.inverse() * (own * centre) - centre
        })
        .collect()
}
