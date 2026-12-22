//! Calibrations written as OpenCV, ROS and Kalibr files and read back.
//!
//! `fixtures/interchange/opencv` was written by OpenCV with the pixels of
//! its `projectPoints` (`tools/compare/opencv/interchange.py write`); `ros`
//! and `kalibr` are in the layouts those tools write. `ours` is what this
//! library writes, compared byte for byte here and read back through OpenCV
//! and PyYAML by the same script's `check`.

use std::path::PathBuf;

use nalgebra::{Point3, UnitQuaternion, Vector3};
use serde_json::{Value, json};
use vision_calibration_core::{
    CameraParams, DistortionKind, DistortionParams, FxFyCxCy, Iso3, ParameterCovariance,
    ProjectionKind, ProjectionParams, SensorKind, SensorParams, Uncertainty,
};
use vision_calibration_pipeline::common::{CalibratedCameras, calibrated_cameras};
use vision_calibration_pipeline::device_seed::{DeviceSeedError, SeedLens};
use vision_calibration_pipeline::interchange::{
    ImportedSeed, InterchangeError, InterchangeExportOptions, InterchangeFile, InterchangeFiles,
    InterchangeFormat, InterchangeImportOptions, TranslationUnit, export_calibration, export_run,
    import_seed,
};

use InterchangeFormat::{KalibrCamchain, OpencvYaml, RosCameraInfo};

// ── building calibrations ────────────────────────────────────────────────────

fn intrinsics() -> FxFyCxCy<f64> {
    FxFyCxCy {
        fx: 901.234_567_890_123_4,
        fy: 899.75,
        cx: 641.5,
        cy: 479.000_000_000_000_1,
    }
}

/// A camera of the model whose every coefficient is another value, not
/// zero; a mix-up of two moves its pixels.
fn camera(
    projection: ProjectionKind,
    distortion: DistortionKind,
    sensor: SensorKind,
) -> CameraParams {
    let value = |name: &str| match name {
        "k1" => -0.21,
        "k2" => 0.083,
        "k3" => 0.0125,
        "k4" => 0.031,
        "k5" => 0.022,
        "k6" => 1.3e-7,
        "p1" => 0.0011,
        "p2" => -0.0007,
        "s1" => 0.0021,
        "s2" => -0.0009,
        "s3" => -0.0017,
        "s4" => 0.0006,
        "lambda" => -0.12,
        "tilt_x" => 0.035,
        "tilt_y" => -0.021,
        other => panic!("a new coefficient {other}: decide its place in every format"),
    };
    let values = |names: &[&str]| names.iter().map(|n| value(n)).collect::<Vec<_>>();
    CameraParams::new(
        ProjectionParams::from_values(projection, &values(projection.param_names())).unwrap(),
        DistortionParams::from_values(distortion, &values(distortion.param_names())).unwrap(),
        SensorParams::from_values(sensor, &values(sensor.param_names())).unwrap(),
        intrinsics(),
    )
}

/// `camera` with the coefficients `names` at zero.
fn zeroed(camera: &CameraParams, names: &[&str]) -> CameraParams {
    let spec = camera.spec().unwrap();
    let zero = |labels: &[&str], values: Vec<f64>| -> Vec<f64> {
        labels
            .iter()
            .zip(values)
            .map(|(l, v)| if names.contains(l) { 0.0 } else { v })
            .collect()
    };
    let distortion = zero(spec.distortion.param_names(), camera.distortion.values());
    let sensor = zero(spec.sensor.param_names(), camera.sensor.values());
    camera
        .clone()
        .with_distortion(DistortionParams::from_values(spec.distortion, &distortion).unwrap())
        .with_sensor(SensorParams::from_values(spec.sensor, &sensor).unwrap())
}

fn brown() -> CameraParams {
    camera(
        ProjectionKind::Pinhole,
        DistortionKind::BrownConrady5,
        SensorKind::Identity,
    )
}

/// The default model's camera, `k3` held at zero: every format has it.
fn plain() -> CameraParams {
    zeroed(&brown(), &["k3"])
}

fn fisheye() -> CameraParams {
    camera(
        ProjectionKind::Equidistant,
        DistortionKind::KannalaBrandt4,
        SensorKind::Identity,
    )
}

fn pose(axis_angle: [f64; 3], t: [f64; 3]) -> Iso3 {
    Iso3::from_parts(
        Vector3::from(t).into(),
        UnitQuaternion::from_scaled_axis(Vector3::from(axis_angle)),
    )
}

/// Three cameras' `cam_se3_rig`, none the identity.
fn mounts() -> [Iso3; 3] {
    [
        pose([0.1, -0.2, 0.05], [0.02, -0.03, 0.01]),
        pose([-0.3, 0.6, 0.9], [-0.12, 0.004, 0.05]),
        pose([1.1, 0.2, -0.4], [0.3, 0.21, -0.07]),
    ]
}

/// The export of workflow `kind` with these cameras; `extra` adds fields.
/// Every workflow's fields are given, and each takes its own.
fn export_of(
    kind: &str,
    cameras: &[CameraParams],
    mounts: &[Iso3],
    extra: Value,
) -> Box<dyn CalibratedCameras> {
    let identity = Iso3::identity();
    let plane = json!({"normal": [0.0, 0.6, 0.8], "distance": -0.3});
    let laser_stats = json!({
        "mean_reproj_error": 0.1,
        "mean_laser_error": 0.1,
        "per_view_reproj_errors": [],
        "per_view_laser_errors": [],
    });
    let single = matches!(
        kind,
        "planar_intrinsics" | "single_cam_handeye" | "laserline_device"
    );
    let mut export = json!({
        "kind": kind,
        "schema_version": 1,
        "camera": cameras[0],
        "cameras": cameras,
        "cam_se3_rig": mounts,
        "cam_se3_target": [],
        "rig_se3_target": [],
        "laser_plane": plane,
        "laser_planes_cam": vec![&plane; cameras.len()],
        "laser_planes_rig": vec![&plane; cameras.len()],
        "stats": laser_stats,
        "per_cam_stats": [],
        "handeye": if single {
            json!({"mode": "eye_in_hand", "gripper_se3_cam": identity, "base_se3_target": identity})
        } else {
            json!({"mode": "eye_in_hand", "gripper_se3_rig": identity, "base_se3_target": identity})
        },
        "mean_reproj_error": 0.1,
        "per_cam_reproj_errors": vec![0.1; cameras.len()],
    });
    for (key, value) in extra.as_object().unwrap() {
        export[key] = value.clone();
    }
    calibrated_cameras(&export.to_string()).unwrap_or_else(|e| panic!("{kind}: {e}"))
}

fn single(camera: &CameraParams) -> Box<dyn CalibratedCameras> {
    export_of(
        "planar_intrinsics",
        std::slice::from_ref(camera),
        &[],
        json!({}),
    )
}

fn rig(cameras: &[CameraParams], mounts: &[Iso3]) -> Box<dyn CalibratedCameras> {
    export_of("rig_extrinsics", cameras, mounts, json!({}))
}

fn ids(names: &[&str]) -> Vec<String> {
    names.iter().map(|n| n.to_string()).collect()
}

fn write(
    export: &dyn CalibratedCameras,
    names: &[&str],
    format: InterchangeFormat,
) -> Result<InterchangeFiles, InterchangeError> {
    export_calibration(
        export,
        &ids(names),
        &vec![[1280, 960]; names.len()],
        format,
        &InterchangeExportOptions::new(),
    )
}

fn read(files: &[InterchangeFile], format: InterchangeFormat) -> ImportedSeed {
    import_seed(files, format, &InterchangeImportOptions::new()).unwrap_or_else(|e| panic!("{e}"))
}

fn lens(import: &ImportedSeed, index: usize) -> &CameraParams {
    match &import.seed.cameras[index].lens {
        SeedLens::Calibrated { camera } => camera,
        other => panic!("not a calibrated lens: {other:?}"),
    }
}

/// Points in front of a camera, metres, over a field of about ±33°.
fn points() -> Vec<Point3<f64>> {
    let mut points = Vec::new();
    for i in -3..=3_i32 {
        for j in -2..=2_i32 {
            let z = 0.5 + 0.1 * f64::from((i + j).rem_euclid(4));
            points.push(Point3::new(
                0.2 * f64::from(i) * z,
                0.21 * f64::from(j) * z,
                z,
            ));
        }
    }
    points
}

fn pixels(camera: &CameraParams, points: &[Point3<f64>]) -> Vec<[f64; 2]> {
    let model = camera.build().unwrap();
    points
        .iter()
        .map(|p| {
            let px = model.project_point(p).expect("the point is in view");
            [px.x, px.y]
        })
        .collect()
}

fn worst(a: &[[f64; 2]], b: &[[f64; 2]]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

// ── reading a written file without this library ─────────────────────────────

/// The numbers of the first flow list after `key` in `text`.
fn list_after(text: &str, key: &str) -> Vec<f64> {
    let after = &text[text
        .find(key)
        .unwrap_or_else(|| panic!("no {key} in {text}"))..];
    let list = &after[after.find('[').unwrap() + 1..after.find(']').unwrap()];
    list.split(',').map(|n| n.trim().parse().unwrap()).collect()
}

/// `[r t]·p` of a row-major rotation and a translation.
fn moved(r: &[f64], t: &[f64], p: &Point3<f64>) -> Point3<f64> {
    Point3::from(Vector3::from_fn(|i, _| {
        r[3 * i] * p.x + r[3 * i + 1] * p.y + r[3 * i + 2] * p.z + t[i]
    }))
}

// ── round trips ─────────────────────────────────────────────────────────────

/// What the format does with a camera of the model whose every coefficient
/// is used: written, or refused for the first coefficient without a place.
/// The table of the module documentation, written out.
fn expected(
    format: InterchangeFormat,
    projection: ProjectionKind,
    distortion: DistortionKind,
    sensor: SensorKind,
) -> Result<(), &'static str> {
    use DistortionKind as D;
    use ProjectionKind as P;
    let distortion = match (format, projection, distortion) {
        (_, _, D::None) => Ok(()),
        (_, _, D::Division1) => Err("lambda"),
        (_, P::Equidistant, D::KannalaBrandt4) => Ok(()),
        (_, P::Equidistant, D::BrownConrady5 | D::ThinPrism9) => Err("p1"),
        (_, P::Equidistant, D::Rational8) => Err("k4"),
        (KalibrCamchain, P::Pinhole, _) => Err("k3"),
        (OpencvYaml | RosCameraInfo, P::Pinhole, D::BrownConrady5 | D::Rational8) => Ok(()),
        (OpencvYaml, P::Pinhole, D::ThinPrism9) => Ok(()),
        (RosCameraInfo, P::Pinhole, D::ThinPrism9) => Err("s1"),
        (OpencvYaml | RosCameraInfo, P::Pinhole, D::KannalaBrandt4) => Err("k4"),
        other => panic!("undecided: {other:?}"),
    };
    let sensor = match (format, projection, sensor) {
        (_, _, SensorKind::Identity) => Ok(()),
        (OpencvYaml, P::Pinhole, SensorKind::Scheimpflug) => Ok(()),
        (_, _, SensorKind::Scheimpflug) => Err("tilt_x"),
        other => panic!("undecided: {other:?}"),
    };
    distortion.and(sensor)
}

/// Every model in every format is written and read back bit for bit, or
/// refused by the coefficient the format lacks.
#[test]
fn every_model_round_trips_or_is_refused() {
    let mut written = 0;
    for format in InterchangeFormat::ALL {
        for projection in ProjectionKind::ALL {
            for distortion in DistortionKind::ALL {
                for sensor in SensorKind::ALL {
                    let what = format!("{format}: {projection:?} {distortion:?} {sensor:?}");
                    let ours = camera(projection, distortion, sensor);
                    let result = write(single(&ours).as_ref(), &["left"], format);
                    let coefficient = match expected(format, projection, distortion, sensor) {
                        Ok(()) => {
                            let files = result.unwrap_or_else(|e| panic!("{what}: {e}"));
                            check_round_trip(&what, &ours, &read(&files.files, format));
                            written += 1;
                            continue;
                        }
                        Err(coefficient) => coefficient,
                    };
                    match result {
                        Err(InterchangeError::NoSlot {
                            camera,
                            coefficient: found,
                            value,
                            model,
                            format: of,
                        }) => {
                            assert_eq!(found, coefficient, "{what}");
                            assert_eq!((camera.as_str(), of), ("left", format), "{what}");
                            assert_eq!(Some(model), ours.spec(), "{what}");
                            assert_ne!(value, 0.0, "{what}");
                        }
                        other => panic!("{what}: {other:?}"),
                    }
                }
            }
        }
    }
    // OpenCV 8 + 2, ROS 3 + 2, Kalibr 1 + 2.
    assert_eq!(written, 18);
}

fn check_round_trip(what: &str, ours: &CameraParams, import: &ImportedSeed) {
    let back = lens(import, 0);
    let bits = |v: Vec<f64>| v.into_iter().map(f64::to_bits).collect::<Vec<_>>();
    // Kalibr numbers its cameras; the id is a comment there.
    let id = if what.starts_with("Kalibr") {
        "cam0"
    } else {
        "left"
    };
    assert_eq!(import.seed.cameras[0].id, id, "{what}");
    assert_eq!(import.seed.cameras[0].image_size, [1280, 960], "{what}");
    assert!(import.omitted.is_empty(), "{what}: {:?}", import.omitted);
    assert!(import.seed.cameras[0].cam_se3_rig.is_none(), "{what}");
    assert_eq!(
        bits(back.blocks()[0].clone()),
        bits(ours.blocks()[0].clone()),
        "{what}"
    );
    assert_eq!(back.projection.kind(), ours.projection.kind(), "{what}");
    assert_eq!(back.sensor.kind(), ours.sensor.kind(), "{what}");
    assert_eq!(
        bits(back.sensor.values()),
        bits(ours.sensor.values()),
        "{what}"
    );
    if ours.distortion.kind() == DistortionKind::None {
        // No format says "none": it is a model's coefficients at zero.
        assert!(back.distortion.values().iter().all(|v| *v == 0.0), "{what}");
    } else {
        assert_eq!(back.distortion.kind(), ours.distortion.kind(), "{what}");
        assert_eq!(
            bits(back.distortion.values()),
            bits(ours.distortion.values()),
            "{what}"
        );
    }
}

/// A camera whose coefficients without a place are zero is the format's
/// camera, whatever its model is called.
#[test]
fn a_model_is_written_when_the_terms_without_a_place_are_zero() {
    use DistortionKind as D;
    use SensorKind::{Identity, Scheimpflug};
    let pinhole = |d, s| camera(ProjectionKind::Pinhole, d, s);
    let fish = |d, s| camera(ProjectionKind::Equidistant, d, s);
    for (format, ours, zero) in [
        (
            OpencvYaml,
            pinhole(D::KannalaBrandt4, Identity),
            &["k4"][..],
        ),
        (OpencvYaml, pinhole(D::Division1, Identity), &["lambda"]),
        (OpencvYaml, fish(D::BrownConrady5, Identity), &["p1", "p2"]),
        (
            OpencvYaml,
            fish(D::KannalaBrandt4, Scheimpflug),
            &["tilt_x", "tilt_y"],
        ),
        (
            RosCameraInfo,
            pinhole(D::ThinPrism9, Identity),
            &["s1", "s2", "s3", "s4"],
        ),
        (
            RosCameraInfo,
            pinhole(D::Rational8, Scheimpflug),
            &["tilt_x", "tilt_y"],
        ),
        (KalibrCamchain, pinhole(D::BrownConrady5, Identity), &["k3"]),
        (
            KalibrCamchain,
            pinhole(D::Rational8, Identity),
            &["k3", "k4", "k5", "k6"],
        ),
        (
            KalibrCamchain,
            pinhole(D::KannalaBrandt4, Scheimpflug),
            &["k3", "k4", "tilt_x", "tilt_y"],
        ),
    ] {
        let ours = zeroed(&ours, zero);
        let what = format!("{format}: {:?}", ours.spec());
        let files = write(single(&ours).as_ref(), &["left"], format).unwrap();
        let import = read(&files.files, format);
        let error = worst(
            &pixels(lens(&import, 0), &points()),
            &pixels(&ours, &points()),
        );
        assert!(error < 1e-9, "{what}: {error} px");
        // One of them back, however small, and there is no file.
        let kept = zeroed(&camera_like(&ours), &zero[1..]);
        assert!(
            write(single(&kept).as_ref(), &["left"], format).is_err(),
            "{what}"
        );
    }
}

/// The fully used camera of `camera`'s model.
fn camera_like(like: &CameraParams) -> CameraParams {
    let spec = like.spec().unwrap();
    camera(spec.projection, spec.distortion, spec.sensor)
}

// ── files written by OpenCV ─────────────────────────────────────────────────

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/interchange")
}

fn fixture(path: &str) -> InterchangeFile {
    InterchangeFile::read(fixtures().join(path)).unwrap()
}

fn fixture_json(path: &str) -> Value {
    serde_json::from_str(&fixture(path).text).unwrap()
}

fn pairs(value: &Value) -> Vec<[f64; 2]> {
    serde_json::from_value(value.clone()).unwrap()
}

fn points_of(value: &Value) -> Vec<Point3<f64>> {
    let points: Vec<[f64; 3]> = serde_json::from_value(value.clone()).unwrap();
    points.into_iter().map(Point3::from).collect()
}

/// Cameras `cv::FileStorage` wrote project as `projectPoints` does.
#[test]
fn opencv_s_files_are_opencv_s_cameras() {
    let expected = fixture_json("opencv/pixels.json");
    let points = points_of(&expected["points"]);
    use DistortionKind as D;
    for (name, distortion, sensor) in [
        ("pinhole4", D::BrownConrady5, SensorKind::Identity),
        ("pinhole5", D::BrownConrady5, SensorKind::Identity),
        ("pinhole8", D::Rational8, SensorKind::Identity),
        ("pinhole12", D::ThinPrism9, SensorKind::Identity),
        ("pinhole14", D::BrownConrady5, SensorKind::Scheimpflug),
        // The length does not name the model.
        ("pinhole14_rational", D::Rational8, SensorKind::Identity),
        ("fisheye", D::KannalaBrandt4, SensorKind::Identity),
    ] {
        let import = read(&[fixture(&format!("opencv/{name}.yml"))], OpencvYaml);
        let camera = lens(&import, 0);
        let spec = camera.spec().unwrap();
        assert_eq!(
            (spec.distortion, spec.sensor),
            (distortion, sensor),
            "{name}"
        );
        assert_eq!(
            spec.projection == ProjectionKind::Equidistant,
            name == "fisheye"
        );
        let error = worst(&pixels(camera, &points), &pairs(&expected[name]));
        assert!(error < 1e-9, "{name}: {error} px");
        if name != "fisheye" {
            assert_eq!(import.omitted, [format!("{name}.avg_reprojection_error")]);
        }
    }
}

/// The R and T `stereoCalibrate` returned, in the board's millimetres: the
/// right camera sees the left camera's points where OpenCV puts them.
#[test]
fn a_stereo_pair_of_opencv_has_its_poses() {
    let expected = fixture_json("opencv/pixels.json");
    let files = [
        fixture("opencv/stereo_left.yml"),
        fixture("opencv/stereo_right.yml"),
    ];
    let options =
        InterchangeImportOptions::new().with_translation_unit(TranslationUnit::Millimetre);
    let import = import_seed(&files, OpencvYaml, &options).unwrap();
    assert!(import.omitted.is_empty());
    let points = points_of(&expected["points"]);
    assert_eq!(import.seed.cameras[0].cam_se3_rig, Some(Iso3::identity()));
    for (index, name) in ["stereo_left", "stereo_right"].into_iter().enumerate() {
        let cam_se3_rig = import.seed.cameras[index].cam_se3_rig.unwrap();
        let seen: Vec<_> = points.iter().map(|p| cam_se3_rig * p).collect();
        let error = worst(
            &pixels(lens(&import, index), &seen),
            &pairs(&expected[name]),
        );
        assert!(error < 1e-9, "{name}: {error} px");
    }

    let error = import_seed(&files, OpencvYaml, &InterchangeImportOptions::new()).unwrap_err();
    assert!(
        matches!(&error, InterchangeError::TranslationUnitMissing { file } if file == "stereo_right.yml"),
        "{error}"
    );
    // One camera of the pair alone has nothing to be posed against.
    let alone = read(&files[1..], OpencvYaml);
    assert_eq!(alone.omitted, ["stereo_right.R", "stereo_right.T"]);
    assert!(alone.seed.cameras[0].cam_se3_rig.is_none());
}

// ── files written by ROS and Kalibr ─────────────────────────────────────────

#[test]
fn ros_files_are_read() {
    let import = read(
        &[
            fixture("ros/parsers_plumb_bob.yaml"),
            fixture("ros/calibrator_rational.yaml"),
            fixture("ros/equidistant.yaml"),
        ],
        RosCameraInfo,
    );
    let cameras = &import.seed.cameras;
    assert_eq!(
        cameras.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(),
        ["left", "head_camera", "fish"]
    );
    assert_eq!(cameras[1].image_size, [1280, 720]);
    assert!(cameras.iter().all(|c| c.cam_se3_rig.is_none()));
    assert_eq!(
        import.omitted,
        [
            "left.binning_x",
            "left.binning_y",
            "left.roi",
            // P of the calibrator's undistorted view, not [K | 0].
            "head_camera.projection_matrix",
        ]
    );
    // By name, k3 the fifth value and k4 to k6 the last three.
    let DistortionParams::BrownConrady5 { params: d } = &lens(&import, 0).distortion else {
        panic!("not Brown-Conrady");
    };
    assert_eq!(
        [d.k1, d.k2, d.p1, d.p2, d.k3],
        [-0.290874, 0.104967, 0.001175, -2.2e-5, 0.0125]
    );
    let DistortionParams::Rational { params: d } = &lens(&import, 1).distortion else {
        panic!("not rational");
    };
    assert_eq!(
        [d.k1, d.k2, d.p1, d.p2, d.k3, d.k4, d.k5, d.k6],
        [
            0.41231, -0.0712, 0.0011, -0.0007, 0.0125, 0.731, 0.022, 0.0013
        ]
    );
    let k = lens(&import, 1).intrinsics;
    assert_eq!(
        [k.fx, k.fy, k.cx, k.cy],
        [923.67185, 921.90412, 639.54119, 358.12077]
    );
    let camera = lens(&import, 2);
    assert_eq!(camera.projection.kind(), ProjectionKind::Equidistant);
    assert_eq!(camera.distortion.values(), [0.021, -0.013, 0.0042, -0.0011]);

    // No model is ROS's own way to say plumb_bob.
    let file = fixture("ros/parsers_plumb_bob.yaml");
    let unnamed = file.text.replace("distortion_model: plumb_bob\n", "");
    let import = read(&[InterchangeFile::new("x.yaml", unnamed)], RosCameraInfo);
    assert_eq!(
        lens(&import, 0).distortion.kind(),
        DistortionKind::BrownConrady5
    );
    // Without a name the file's is the id.
    let unnamed = file.text.replace("camera_name: left\n", "");
    let import = read(&[InterchangeFile::new("x.yaml", unnamed)], RosCameraInfo);
    assert_eq!(import.seed.cameras[0].id, "x");
}

#[test]
fn a_kalibr_chain_is_read_in_flow_and_block_style() {
    for file in ["kalibr/camchain.yaml", "kalibr/camchain_block.yaml"] {
        let import = read(&[fixture(file)], KalibrCamchain);
        let cameras = &import.seed.cameras;
        assert_eq!(
            cameras.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(),
            ["cam0", "cam1", "cam2"]
        );
        assert_eq!(cameras[0].image_size, [752, 480]);
        assert_eq!(
            import.omitted,
            [
                "cam0.T_cam_imu",
                "cam0.cam_overlaps",
                "cam0.rostopic",
                "cam0.timeshift_cam_imu",
                "cam1.cam_overlaps",
                "cam1.rostopic",
                "cam2.cam_overlaps",
                "cam2.rostopic",
            ]
        );
        let DistortionParams::BrownConrady5 { params: d } = &lens(&import, 0).distortion else {
            panic!("radtan is Brown-Conrady");
        };
        assert_eq!(
            [d.k1, d.k2, d.k3, d.p1, d.p2],
            [-0.29, 0.075, 0.0, 0.0011, -0.0007]
        );
        assert_eq!(
            lens(&import, 1).projection.kind(),
            ProjectionKind::Equidistant
        );
        assert_eq!(lens(&import, 2).distortion.kind(), DistortionKind::None);
        // By hand: a quarter turn about z and (−0.11, 0.002, 1e−7), then a
        // half turn about y and (0.05, −0.07, 0.9).
        let p = Point3::new(0.3, 0.2, 1.0);
        let cam1 = Point3::new(-0.2 - 0.11, 0.3 + 0.002, 1.0 + 1e-7);
        let cam2 = Point3::new(-cam1.x + 0.05, cam1.y - 0.07, -cam1.z + 0.9);
        for (camera, expected) in cameras.iter().zip([p, cam1, cam2]) {
            let got = camera.cam_se3_rig.unwrap() * p;
            assert!((got - expected).norm() < 1e-12, "{}: {got}", camera.id);
        }
    }
}

// ── the rig ─────────────────────────────────────────────────────────────────

/// A point through the text's own `R`, `T` and `T_cn_cnm1` lands where the
/// calibration's mounts put it, and the mounts read back.
#[test]
fn a_rig_s_poses_have_the_formats_directions() {
    let mounts = mounts();
    let export = rig(&[plain(), fisheye(), plain()], &mounts);
    let names = ["left", "mid", "right"];
    // A point in the rig frame, seen by each camera.
    let p = Point3::new(0.13, -0.24, 0.9);
    let seen = mounts.map(|m| m * p);

    let opencv = write(export.as_ref(), &names, OpencvYaml).unwrap();
    assert_eq!(
        opencv
            .files
            .iter()
            .map(|f| f.file_name.as_str())
            .collect::<Vec<_>>(),
        ["left.yml", "mid.yml", "right.yml"]
    );
    assert!(!opencv.files[0].text.contains("\nR:"));
    for index in [1, 2] {
        let text = &opencv.files[index].text;
        assert!(text.contains("reference_camera: \"left\"\n"));
        assert!(text.contains("translation_unit: \"m\"\n"));
        let (r, t) = (list_after(text, "\nR:"), list_after(text, "\nT:"));
        let got = moved(&r, &t, &seen[0]);
        assert!((got - seen[index]).norm() < 1e-12, "camera {index}: {got}");
        let wrong = moved(&r, &t, &seen[index]);
        assert!(
            (wrong - seen[0]).norm() > 1e-2,
            "the test sees no direction"
        );
    }

    let kalibr = write(export.as_ref(), &names, KalibrCamchain).unwrap();
    let [chain] = &kalibr.files[..] else {
        panic!("one file");
    };
    assert_eq!(chain.file_name, "camchain.yaml");
    let mut at = seen[0];
    for index in [1, 2] {
        let camera = &chain.text[chain
            .text
            .find(&format!("cam{index}: # {}", names[index]))
            .unwrap()..];
        let rows = &camera[camera.find("T_cn_cnm1:").unwrap()..];
        let m: Vec<Vec<f64>> = rows
            .lines()
            .skip(1)
            .take(4)
            .map(|line| list_after(line, "- "))
            .collect();
        let r = [&m[0][..3], &m[1][..3], &m[2][..3]].concat();
        at = moved(&r, &[m[0][3], m[1][3], m[2][3]], &at);
        assert!((at - seen[index]).norm() < 1e-12, "camera {index}: {at}");
        assert_eq!(m[3], [0.0, 0.0, 0.0, 1.0]);
    }

    for (files, format) in [(&opencv, OpencvYaml), (&kalibr, KalibrCamchain)] {
        let import = read(&files.files, format);
        for (camera, mount) in import.seed.cameras.iter().zip(&mounts) {
            let expected = mount * mounts[0].inverse();
            let got = camera.cam_se3_rig.unwrap();
            let error = (got.to_homogeneous() - expected.to_homogeneous())
                .abs()
                .max();
            assert!(error < 1e-12, "{format}, {}: {error}", camera.id);
        }
        // The rig frame was not the first camera's, and only that is lost.
        assert_eq!(files.omitted, ["left.cam_se3_rig"], "{format}");
        assert!(import.omitted.is_empty());
    }
    let ros = write(export.as_ref(), &names, RosCameraInfo).unwrap();
    assert_eq!(
        ros.omitted,
        ["left.cam_se3_rig", "mid.cam_se3_rig", "right.cam_se3_rig"]
    );
}

/// Half turns about each axis, where a rotation matrix's trace is −1.
#[test]
fn a_half_turn_survives() {
    let half = |axis: usize| {
        let mut q = [0.0; 4];
        q[axis] = 1.0;
        Iso3::from_parts(
            Vector3::new(0.1, -0.2, 0.3).into(),
            UnitQuaternion::new_unchecked(nalgebra::Quaternion::new(0.0, q[0], q[1], q[2])),
        )
    };
    let mounts = [Iso3::identity(), half(0), half(1), half(2)];
    let cameras = vec![plain(); 4];
    for format in [OpencvYaml, KalibrCamchain] {
        let files = write(
            rig(&cameras, &mounts).as_ref(),
            &["a", "b", "c", "d"],
            format,
        )
        .unwrap();
        // The first camera's frame is the rig's: nothing is lost.
        assert!(files.omitted.is_empty(), "{format}: {:?}", files.omitted);
        let import = read(&files.files, format);
        for (camera, mount) in import.seed.cameras.iter().zip(&mounts) {
            let got = camera.cam_se3_rig.unwrap().to_homogeneous();
            let error = (got - mount.to_homogeneous()).abs().max();
            assert!(error < 1e-12, "{format}, {}: {error}", camera.id);
        }
    }
}

// ── the files this library writes ───────────────────────────────────────────

/// A folder of `ours`, its format and its cameras by id.
type Written = (
    &'static str,
    InterchangeFormat,
    Vec<(&'static str, CameraParams)>,
);

/// What `ours` holds: each format's cameras that it can write.
fn ours() -> Vec<Written> {
    use DistortionKind as D;
    use SensorKind::{Identity, Scheimpflug};
    let pinhole = |d, s| camera(ProjectionKind::Pinhole, d, s);
    vec![
        (
            "opencv",
            OpencvYaml,
            vec![
                ("undistorted", pinhole(D::None, Identity)),
                ("brown", brown()),
                ("rational", pinhole(D::Rational8, Identity)),
                ("prism", pinhole(D::ThinPrism9, Identity)),
                ("tilted", pinhole(D::BrownConrady5, Scheimpflug)),
                ("tilted_rational", pinhole(D::Rational8, Scheimpflug)),
                ("fisheye", fisheye()),
            ],
        ),
        (
            "ros",
            RosCameraInfo,
            vec![
                ("brown", brown()),
                ("rational", pinhole(D::Rational8, Identity)),
                ("fisheye", fisheye()),
            ],
        ),
        (
            "kalibr",
            KalibrCamchain,
            vec![
                ("left", plain()),
                ("fisheye", fisheye()),
                ("right", plain()),
            ],
        ),
    ]
}

/// The committed files are what the library writes, so that `check` of the
/// OpenCV script and a load in ROS or Kalibr test today's writer. Regenerate
/// with `INTERCHANGE_BLESS=1` and run `check`.
#[test]
fn the_files_are_the_committed_ones() {
    let bless = std::env::var_os("INTERCHANGE_BLESS").is_some();
    // Mounts by exact numbers, so the files are the same on every platform.
    let mount = |i: usize| {
        let q = [
            nalgebra::Quaternion::new(1.0, 0.0, 0.0, 0.0),
            nalgebra::Quaternion::new(0.96, 0.0, 0.28, 0.0),
            nalgebra::Quaternion::new(0.6, 0.0, 0.0, 0.8),
        ][i % 3];
        Iso3::from_parts(
            Vector3::new(-0.12 * i as f64, 0.004 * i as f64, 0.05 * i as f64).into(),
            UnitQuaternion::new_unchecked(q),
        )
    };
    let points = points();
    let (mut all_pixels, mut sizes) = (json!({}), json!({}));
    for (folder, format, cameras) in ours() {
        let (names, params): (Vec<&str>, Vec<CameraParams>) = cameras.into_iter().unzip();
        let mounts: Vec<Iso3> = (0..names.len()).map(mount).collect();
        let files = write(rig(&params, &mounts).as_ref(), &names, format).unwrap();
        // Equal inputs, equal bytes.
        assert_eq!(
            files,
            write(rig(&params, &mounts).as_ref(), &names, format).unwrap()
        );
        for file in &files.files {
            let path = fixtures().join("ours").join(folder).join(&file.file_name);
            if bless {
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(&path, &file.text).unwrap();
            }
            let committed = std::fs::read_to_string(&path).unwrap();
            assert_eq!(file.text, committed, "{}", path.display());
        }
        for (index, (name, params)) in names.iter().zip(&params).enumerate() {
            // ROS holds no poses: its cameras are seen from their own frames.
            let seen: Vec<_> = match format {
                RosCameraInfo => points.clone(),
                _ => points.iter().map(|p| mounts[index] * p).collect(),
            };
            let key = match format {
                KalibrCamchain => format!("kalibr/camchain/cam{index}"),
                _ => format!("{folder}/{name}"),
            };
            // Only the pixels: a point behind a turned camera has none.
            let model = params.build().unwrap();
            let px: Vec<[f64; 2]> = seen
                .iter()
                .map(|p| {
                    let px = model.project_point(p).expect("in view");
                    [px.x, px.y]
                })
                .collect();
            all_pixels[&key] = json!(px);
            sizes[&key] = json!([1280, 960]);
        }
    }
    let path = fixtures().join("ours/pixels.json");
    if bless {
        let points: Vec<[f64; 3]> = points.iter().map(|p| [p.x, p.y, p.z]).collect();
        let text = json!({"points": points, "sizes": sizes, "pixels": all_pixels}).to_string();
        std::fs::write(&path, text + "\n").unwrap();
    }
    let committed = fixture_json("ours/pixels.json");
    for (key, px) in all_pixels.as_object().unwrap() {
        let error = worst(&pairs(px), &pairs(&committed["pixels"][key]));
        assert!(error < 1e-9, "{key}: {error} px");
    }
}

/// Every number is one to PyYAML, whose rule for a float needs a point and
/// a signed exponent.
#[test]
fn a_yaml_1_1_reader_takes_every_number_as_one() {
    // The patterns of PyYAML's resolver for `float` and `int`.
    let float = regex::Regex::new(r"^[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+][0-9]+)?$").unwrap();
    let int = regex::Regex::new(r"^(?:0|[-+]?[1-9][0-9_]*)$").unwrap();
    let mut tiny = brown();
    tiny.intrinsics.cx = 1.5e-300;
    tiny.intrinsics.cy = 6.4e20;
    let tiny = zeroed(&tiny, &["k3"]);
    for format in InterchangeFormat::ALL {
        let files = write(single(&tiny).as_ref(), &["left"], format).unwrap();
        let mut floats = 0;
        for line in files.files[0].text.lines().filter(|l| l.contains('[')) {
            let list = &line[line.find('[').unwrap() + 1..line.rfind(']').unwrap()];
            for number in list.split(", ") {
                let is_size = line.contains("resolution");
                assert!(
                    if is_size {
                        int.is_match(number)
                    } else {
                        float.is_match(number)
                    },
                    "{format}: {number}"
                );
                floats += usize::from(!is_size);
            }
        }
        assert!(floats >= 8, "{format}");
        assert!(files.files[0].text.contains("1.5e-300"));
        assert!(files.files[0].text.contains("6.4e+20"));
        let back = read(&files.files, format);
        assert_eq!(
            lens(&back, 0).intrinsics.cx.to_bits(),
            1.5e-300_f64.to_bits()
        );
    }
}

// ── what is left out ────────────────────────────────────────────────────────

/// Every workflow's export says what the file does not hold of it.
#[test]
fn what_a_file_does_not_hold_is_listed() {
    let labels = vec!["cam0.fx".to_string()];
    let uncertainty = serde_json::to_value(Uncertainty::Available(ParameterCovariance::new(
        labels,
        vec![vec![1.0]],
        vec![],
        10,
        5,
    )))
    .unwrap();
    let extra = |cameras: usize| {
        json!({
            "uncertainty": uncertainty,
            "target_cover": {"thickness_m": 0.0015, "refractive_index": 1.5},
            "blur_shift": {"u": 0.01, "v": -0.02},
            "blur_shifts": vec![json!({"u": 0.01, "v": -0.02}); cameras],
        })
    };
    let one: [(&str, &[&str]); 3] = [
        (
            "planar_intrinsics",
            &["a.blur_shift", "target_cover", "uncertainty"],
        ),
        (
            "single_cam_handeye",
            &["handeye", "target_cover", "uncertainty"],
        ),
        (
            "laserline_device",
            &["a.laser_plane", "target_cover", "uncertainty"],
        ),
    ];
    for (kind, omitted) in one {
        let export = export_of(kind, &[plain()], &[], extra(1));
        for format in InterchangeFormat::ALL {
            let files = write(export.as_ref(), &["a"], format).unwrap();
            assert_eq!(files.omitted, omitted, "{kind}, {format}");
            // The files say where the uncertainty is.
            assert!(
                files.files[0]
                    .text
                    .contains("uncertainty is not in this file")
            );
        }
    }
    let two: [(&str, &[&str]); 4] = [
        (
            "rig_extrinsics",
            &["blur_shift", "target_cover", "uncertainty"],
        ),
        (
            "rig_handeye",
            &["blur_shift", "handeye", "target_cover", "uncertainty"],
        ),
        (
            "rig_laserline_device",
            &["laser_plane", "target_cover", "uncertainty"],
        ),
        (
            "rig_handeye_laserline",
            &["laser_plane", "handeye", "target_cover", "uncertainty"],
        ),
    ];
    let mounts = [Iso3::identity(), mounts()[1]];
    for (kind, omitted) in two {
        let export = export_of(kind, &[plain(), plain()], &mounts, extra(2));
        for format in InterchangeFormat::ALL {
            let per_camera = |what: &str| matches!(what, "blur_shift" | "laser_plane");
            let mut expected = Vec::new();
            for id in ["a", "b"] {
                if format == RosCameraInfo {
                    expected.push(format!("{id}.cam_se3_rig"));
                }
                expected.extend(
                    omitted
                        .iter()
                        .filter(|w| per_camera(w))
                        .map(|w| format!("{id}.{w}")),
                );
            }
            expected.extend(
                omitted
                    .iter()
                    .filter(|w| !per_camera(w))
                    .map(|w| w.to_string()),
            );
            let files = write(export.as_ref(), &["a", "b"], format).unwrap();
            assert_eq!(files.omitted, expected, "{kind}, {format}");
        }
    }
    // Nothing to leave out, nothing listed.
    let files = write(single(&plain()).as_ref(), &["a"], OpencvYaml).unwrap();
    assert!(files.omitted.is_empty());
}

// ── refusals of an export ───────────────────────────────────────────────────

#[test]
fn an_export_that_is_not_the_formats_is_refused() {
    let export =
        |camera: &CameraParams, names: &[&str]| write(single(camera).as_ref(), names, OpencvYaml);

    let homography = plain().with_sensor(SensorParams::Homography {
        h: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    });
    for format in InterchangeFormat::ALL {
        let error = write(single(&homography).as_ref(), &["a"], format).unwrap_err();
        assert!(
            matches!(&error, InterchangeError::NoModel { camera, part, .. }
                if camera == "a" && part == "sensor homography"),
            "{error}"
        );
    }

    // The default model's one term Kalibr lacks: the message has the fix.
    let error = write(single(&brown()).as_ref(), &["a"], KalibrCamchain).unwrap_err();
    let text = error.to_string();
    assert!(
        text.contains("camera `a`")
            && text.contains("k3 = 1.25e-2")
            && text.contains("camera.fix.distortion: [\"k3\"]"),
        "{text}"
    );

    for id in [
        "",
        ".",
        "..",
        "a/b",
        "a\\b",
        "a:b",
        "a\nb",
        "a\"b",
        "a*",
        ".a",
        "a.",
        " a",
        "a ",
        "NUL",
        "com1",
        "aux.left",
        "a\u{2028}b",
    ] {
        let error = export(&plain(), &[id]).unwrap_err();
        assert!(
            matches!(&error, InterchangeError::CameraId { id: of, .. } if of == id),
            "{id:?}: {error}"
        );
    }
    for id in [
        "cam0",
        "left camera",
        "a.b",
        "com10",
        "caméra",
        "1",
        "x-y_z",
    ] {
        for format in InterchangeFormat::ALL {
            let files = write(single(&plain()).as_ref(), &[id], format).unwrap();
            let import = read(&files.files, format);
            let expected = if format == KalibrCamchain { "cam0" } else { id };
            assert_eq!(import.seed.cameras[0].id, expected);
        }
    }
    // One file on macOS and Windows.
    let pair = rig(&[plain(), plain()], &[Iso3::identity(), mounts()[1]]);
    let error = write(pair.as_ref(), &["Left", "left"], OpencvYaml).unwrap_err();
    assert!(
        matches!(error, InterchangeError::CameraId { .. }),
        "{error}"
    );

    let error = export(&plain(), &["a", "b"]).unwrap_err();
    assert!(
        matches!(
            error,
            InterchangeError::Seed(DeviceSeedError::ExportCameraCount { .. })
        ),
        "{error}"
    );
    let error = write(pair.as_ref(), &["a", "a"], OpencvYaml).unwrap_err();
    assert!(
        matches!(
            error,
            InterchangeError::Seed(DeviceSeedError::DuplicateCameraId { .. })
        ),
        "{error}"
    );
    let error = export_run(fixtures(), OpencvYaml, &InterchangeExportOptions::new()).unwrap_err();
    assert!(matches!(error, InterchangeError::Run { .. }), "{error}");
}

// ── refusals of an import ───────────────────────────────────────────────────

/// An OpenCV file of these coefficients; `extra` is appended.
fn opencv(name: &str, d: &str, extra: &str) -> InterchangeFile {
    let count = d.split(',').count();
    InterchangeFile::new(
        name,
        format!(
            "%YAML:1.0\n---\nimage_width: 640\nimage_height: 480\ncamera_matrix: \
             !!opencv-matrix\n   rows: 3\n   cols: 3\n   dt: d\n   data: [500., 0., 320., 0., \
             501., 240., 0., 0., 1.]\ndistortion_coefficients: !!opencv-matrix\n   rows: 1\n   \
             cols: {count}\n   dt: d\n   data: [{d}]\n{extra}"
        ),
    )
}

const FIVE: &str = "0.1, 0.2, 0.001, 0.002, 0.3";
const R: &str = "R: !!opencv-matrix\n   rows: 3\n   cols: 3\n   dt: d\n   data: [0., -1., 0., 1., \
                 0., 0., 0., 0., 1.]\n";
const T: &str = "T: !!opencv-matrix\n   rows: 3\n   cols: 1\n   dt: d\n   data: [100., 0., 2.]\n";

fn import(
    files: &[InterchangeFile],
    format: InterchangeFormat,
    options: InterchangeImportOptions,
) -> Result<ImportedSeed, InterchangeError> {
    import_seed(files, format, &options)
}

/// The error of `file` with one text replaced by another.
fn changed(
    file: &InterchangeFile,
    from: &str,
    to: &str,
    format: InterchangeFormat,
) -> InterchangeError {
    assert!(file.text.contains(from), "{from:?} is not in {}", file.text);
    let text = file.text.replacen(from, to, 1);
    let file = InterchangeFile::new(file.file_name.clone(), text);
    match import(&[file], format, InterchangeImportOptions::new()) {
        Ok(_) => panic!("{format}: {from:?} -> {to:?} was read"),
        Err(error) => error,
    }
}

#[test]
fn four_opencv_coefficients_need_their_projection() {
    let file = opencv("a.yml", "0.1, 0.02, 0.001, 0.002", "");
    let none = InterchangeImportOptions::new;
    let error = import(std::slice::from_ref(&file), OpencvYaml, none()).unwrap_err();
    assert!(
        matches!(error, InterchangeError::AmbiguousProjection { .. }),
        "{error}"
    );
    let as_kind = |kind| {
        import(
            std::slice::from_ref(&file),
            OpencvYaml,
            none().with_projection(kind),
        )
        .unwrap()
    };
    let DistortionParams::BrownConrady5 { params } = &lens(&as_kind(ProjectionKind::Pinhole), 0)
        .distortion
        .clone()
    else {
        panic!("a pinhole camera's");
    };
    assert_eq!(
        [params.k1, params.k2, params.p1, params.p2],
        [0.1, 0.02, 0.001, 0.002]
    );
    let fish = as_kind(ProjectionKind::Equidistant);
    assert_eq!(
        lens(&fish, 0).projection.kind(),
        ProjectionKind::Equidistant
    );
    assert_eq!(
        lens(&fish, 0).distortion.values(),
        [0.1, 0.02, 0.001, 0.002]
    );

    // An option that contradicts the file is not taken over it.
    for file in [
        opencv("a.yml", FIVE, ""),
        opencv("a.yml", "0.1, 0.02, 0.001, 0.002", "fisheye_model: 0\n"),
    ] {
        let error = import(
            &[file],
            OpencvYaml,
            none().with_projection(ProjectionKind::Equidistant),
        )
        .unwrap_err();
        assert!(
            matches!(&error, InterchangeError::Contradiction { what, .. } if what == "projection"),
            "{error}"
        );
    }
}

#[test]
fn what_an_opencv_file_cannot_say_is_refused() {
    let file = opencv("a.yml", FIVE, "");
    let invalid = |from: &str, to: &str, of: &str, says: &str| {
        let error = changed(&file, from, to, OpencvYaml);
        assert!(
            matches!(&error, InterchangeError::InvalidValue { key, message, .. }
                if key == of && message.contains(says)),
            "{from:?} -> {to:?}: {error}"
        );
    };
    invalid("500., 0., 320.", "500., 0.1, 320.", "camera_matrix", "skew");
    invalid(
        "500., 0., 320.",
        "-500., 0., 320.",
        "camera_matrix",
        "positive",
    );
    invalid("0., 0., 1.]", "0., 0., 2.]", "camera_matrix", "form");
    invalid("500.,", ".Nan,", "camera_matrix.data", "finite");
    invalid("500.,", "'500.',", "camera_matrix.data", "not a number");
    invalid("rows: 3", "rows: 2", "camera_matrix", "9 values");
    invalid("dt: d", "dt: \"2d\"", "camera_matrix.dt", "2d");
    invalid(
        "image_width: 640",
        "image_width: 640.5",
        "image_width",
        "whole",
    );
    invalid(
        &format!("cols: 5\n   dt: d\n   data: [{FIVE}]"),
        "cols: 3\n   dt: d\n   data: [1., 2., 3.]",
        "distortion_coefficients",
        "3 values",
    );
    invalid(
        "distortion_coefficients",
        "fisheye_model: 1\ndistortion_coefficients",
        "distortion_coefficients",
        "fisheye camera has 4",
    );
    invalid(
        "distortion_coefficients",
        "fisheye_model: 2\ndistortion_coefficients",
        "fisheye_model",
        "2",
    );

    // A denominator and a prism: a camera OpenCV has and we do not.
    let both = opencv(
        "a.yml",
        "0.1, 0.2, 0., 0., 0., 0.4, 0., 0., 0., 0.001, 0., 0.",
        "",
    );
    let error = import(&[both], OpencvYaml, InterchangeImportOptions::new()).unwrap_err();
    assert!(error.to_string().contains("together"), "{error}");

    // The keys of OpenCV 2's sample: the error lists what is there.
    let error = changed(&file, "camera_matrix", "Camera_Matrix", OpencvYaml);
    assert!(
        matches!(&error, InterchangeError::MissingKey { key, found, .. }
            if key == "camera_matrix" && found.contains(&"Camera_Matrix".to_string())),
        "{error}"
    );
    let error = changed(
        &file,
        "image_height: 480\n",
        "image_width: 640\n",
        OpencvYaml,
    );
    // The line is the file's, with OpenCV's own first line counted.
    assert!(
        matches!(&error, InterchangeError::Yaml { line: 4, .. }),
        "{error}"
    );

    let zero = changed(
        &file,
        "[500., 0., 320., 0., 501., 240., 0., 0., 1.]",
        "[0., 0., 0., 0., 0., 0., 0., 0., 0.]",
        OpencvYaml,
    );
    assert!(
        matches!(zero, InterchangeError::Uncalibrated { .. }),
        "{zero}"
    );
}

#[test]
fn an_opencv_rig_states_its_poses_whole() {
    let left = opencv("left.yml", FIVE, "");
    let posed = |extra: &str| opencv("right.yml", FIVE, &format!("{R}{T}{extra}"));
    let mm = || InterchangeImportOptions::new().with_translation_unit(TranslationUnit::Millimetre);
    let run = |right: InterchangeFile, options| import(&[left.clone(), right], OpencvYaml, options);
    let t = |import: ImportedSeed| {
        import.seed.cameras[1]
            .cam_se3_rig
            .unwrap()
            .translation
            .vector
    };

    let millimetres = "translation_unit: \"mm\"\n";
    let expected = Vector3::new(0.1, 0.0, 0.002);
    assert_eq!(t(run(posed(""), mm()).unwrap()), expected);
    assert_eq!(
        t(run(posed(millimetres), InterchangeImportOptions::new()).unwrap()),
        expected
    );
    let cm = run(
        posed("translation_unit: cm\n"),
        InterchangeImportOptions::new(),
    )
    .unwrap();
    assert_eq!(t(cm), Vector3::new(1.0, 0.0, 0.02));

    let error = run(posed("translation_unit: m\n"), mm()).unwrap_err();
    assert!(
        matches!(&error, InterchangeError::Contradiction { what, .. } if what == "translation unit"),
        "{error}"
    );
    let error = run(posed("translation_unit: inch\n"), mm()).unwrap_err();
    assert!(
        matches!(&error, InterchangeError::InvalidValue { key, .. } if key == "translation_unit"),
        "{error}"
    );
    // Posed in the frame of a camera that is not the first.
    let error = run(posed("reference_camera: other\n"), mm()).unwrap_err();
    assert!(
        matches!(&error, InterchangeError::InvalidValue { key, .. } if key == "reference_camera"),
        "{error}"
    );
    run(posed("reference_camera: left\n"), mm()).unwrap();
    let named = mm().with_camera_ids(ids(&["other", "b"]));
    run(posed("reference_camera: other\n"), named).unwrap();

    let error = import(&[posed(""), left.clone()], OpencvYaml, mm()).unwrap_err();
    assert!(error.to_string().contains("first file"), "{error}");
    let third = opencv("third.yml", FIVE, "");
    let error = import(&[left.clone(), posed(""), third], OpencvYaml, mm()).unwrap_err();
    assert!(
        matches!(
            error,
            InterchangeError::Seed(DeviceSeedError::PartialMounts)
        ),
        "{error}"
    );
    let error = run(opencv("right.yml", FIVE, T), mm()).unwrap_err();
    assert!(
        matches!(&error, InterchangeError::MissingKey { key, .. } if key == "R"),
        "{error}"
    );

    // A reflection and a rotation off by more than print's rounding.
    for (from, to) in [
        ("[0., -1., 0., 1.", "[0., 1., 0., 1."),
        ("[0., -1.,", "[0., -1.01,"),
    ] {
        let mut right = posed("");
        right.text = right.text.replace(from, to);
        let error = run(right, mm()).unwrap_err();
        assert!(
            matches!(&error, InterchangeError::InvalidValue { key, message, .. }
                if key == "R" && message.contains("rotation")),
            "{error}"
        );
    }
    // Rounding is projected away.
    let mut right = posed("");
    right.text = right.text.replace("[0., -1.,", "[0., -1.0004,");
    let import = run(right, mm()).unwrap();
    let r = import.seed.cameras[1].cam_se3_rig.unwrap().rotation;
    assert!((r.norm() - 1.0).abs() < 1e-15);
    assert!((r * Vector3::x() - Vector3::y()).norm() < 1e-12);
}

#[test]
fn ids_and_sizes_are_the_options_or_the_files() {
    let new = InterchangeImportOptions::new;
    let file = opencv("a.yml", FIVE, "note: hand-made\n");
    let unsized_file = InterchangeFile::new(
        "a.yml",
        file.text
            .replace("image_width: 640\nimage_height: 480\n", ""),
    );
    let one =
        |file: &InterchangeFile, options| import(std::slice::from_ref(file), OpencvYaml, options);

    let error = one(&unsized_file, new()).unwrap_err();
    assert!(
        matches!(&error, InterchangeError::ImageSizeMissing { camera, .. } if camera == "a"),
        "{error}"
    );
    let seed = one(&unsized_file, new().with_image_sizes(vec![[800, 600]]))
        .unwrap()
        .seed;
    assert_eq!(seed.cameras[0].image_size, [800, 600]);
    one(&file, new().with_image_sizes(vec![[640, 480]])).unwrap();
    let error = one(&file, new().with_image_sizes(vec![[480, 640]])).unwrap_err();
    assert!(
        matches!(&error, InterchangeError::Contradiction { stated, given, .. }
            if stated == "640x480" && given == "480x640"),
        "{error}"
    );

    let import = one(&file, new().with_camera_ids(ids(&["left"]))).unwrap();
    assert_eq!(import.seed.cameras[0].id, "left");
    assert_eq!(import.omitted, ["left.note"]);
    for options in [
        new().with_camera_ids(ids(&["a", "b"])),
        new().with_image_sizes(vec![]),
    ] {
        let error = one(&file, options).unwrap_err();
        assert!(
            matches!(error, InterchangeError::OptionCount { cameras: 1, .. }),
            "{error}"
        );
    }

    let error = import_seed(&[], OpencvYaml, &new()).unwrap_err();
    assert!(matches!(
        error,
        InterchangeError::Seed(DeviceSeedError::NoCameras)
    ));
    let error = import_seed(&[file.clone(), file], OpencvYaml, &new()).unwrap_err();
    assert!(
        matches!(&error, InterchangeError::Seed(DeviceSeedError::DuplicateCameraId { id }) if id == "a"),
        "{error}"
    );
    let error = InterchangeFile::read(fixtures().join("absent.yml")).unwrap_err();
    assert!(matches!(error, InterchangeError::Io { .. }), "{error}");
}

#[test]
fn what_a_ros_file_cannot_say_is_refused() {
    let file = fixture("ros/parsers_plumb_bob.yaml");
    let error = changed(&file, "plumb_bob", "thin_prism", RosCameraInfo);
    assert!(
        matches!(&error, InterchangeError::UnsupportedModel { model, .. } if model == "thin_prism"),
        "{error}"
    );
    // plumb_bob has five values; the fisheye model's four are not its.
    let error = changed(&file, "plumb_bob", "rational_polynomial", RosCameraInfo);
    assert!(
        matches!(&error, InterchangeError::InvalidValue { key, message, .. }
            if key == "distortion_coefficients" && message.contains("8 or 12 or 14")),
        "{error}"
    );
    let error = changed(&file, "plumb_bob", "equidistant", RosCameraInfo);
    assert!(
        matches!(error, InterchangeError::InvalidValue { .. }),
        "{error}"
    );
    // How ROS writes a camera that was never calibrated.
    let error = changed(
        &file,
        "[533.516, 0, 341.945, 0, 533.601, 233.769, 0, 0, 1]",
        "[0, 0, 0, 0, 0, 0, 0, 0, 0]",
        RosCameraInfo,
    );
    assert!(
        matches!(error, InterchangeError::Uncalibrated { .. }),
        "{error}"
    );
    let error = changed(
        &file,
        "533.516, 0, 341.945",
        "533.516, 0.5, 341.945",
        RosCameraInfo,
    );
    assert!(error.to_string().contains("skew"), "{error}");
    let error = changed(&file, "image_width: 640\n", "", RosCameraInfo);
    assert!(
        matches!(error, InterchangeError::MissingKey { .. }),
        "{error}"
    );

    // A stereo pair's rectification is not a lens: it is listed.
    let stereo = file
        .text
        .replace(
            "data: [1, 0, 0, 0, 1, 0, 0, 0, 1]",
            "data: [0, -1, 0, 1, 0, 0, 0, 0, 1]",
        )
        .replace("341.945, 0, 0, 533.601", "341.945, -64.0, 0, 533.601");
    let import = read(&[InterchangeFile::new("left.yaml", stereo)], RosCameraInfo);
    assert_eq!(
        import.omitted[..2],
        ["left.rectification_matrix", "left.projection_matrix"]
    );
    let options = InterchangeImportOptions::new().with_projection(ProjectionKind::Equidistant);
    let error = import_seed(&[file], RosCameraInfo, &options).unwrap_err();
    assert!(
        matches!(error, InterchangeError::Contradiction { .. }),
        "{error}"
    );
}

#[test]
fn what_a_kalibr_chain_cannot_say_is_refused() {
    let file = fixture("kalibr/camchain.yaml");
    for model in ["omni", "ds", "eucm"] {
        let error = changed(
            &file,
            "camera_model: pinhole",
            &format!("camera_model: {model}"),
            KalibrCamchain,
        );
        assert!(
            matches!(&error, InterchangeError::UnsupportedModel { key, model: of, .. }
                if key == "cam0.camera_model" && of == model),
            "{error}"
        );
    }
    let error = changed(&file, "radtan", "fov", KalibrCamchain);
    assert!(
        matches!(&error, InterchangeError::UnsupportedModel { model, .. } if model == "fov"),
        "{error}"
    );
    let invalid = |from: &str, to: &str, of: &str| {
        let error = changed(&file, from, to, KalibrCamchain);
        assert!(
            matches!(&error, InterchangeError::InvalidValue { key, .. } if key == of),
            "{from:?} -> {to:?}: {error}"
        );
    };
    invalid("[461.629, 460.152,", "[460.152,", "cam0.intrinsics");
    invalid("[-0.29, 0.075,", "[0.075,", "cam0.distortion_coeffs");
    invalid("[752, 480]", "[752]", "cam0.resolution");
    invalid(
        "[0.0, -1.0, 0.0, -0.11]",
        "[0.0, 1.0, 0.0, -0.11]",
        "cam1.T_cn_cnm1",
    );
    invalid(
        "[0.0, -1.0, 0.0, -0.11]",
        "[0.0, -1.0, 0.0]",
        "cam1.T_cn_cnm1",
    );
    invalid("T_cam_imu", "T_cn_cnm1", "cam0.T_cn_cnm1");
    let last_row = "[0.0, 0.0, 1.0, 1.0e-07]\n  - [0.0, 0.0, 0.0, 1.0]";
    invalid(
        last_row,
        "[0.0, 0.0, 1.0, 1.0e-07]\n  - [0.0, 0.0, 0.1, 1.0]",
        "cam1.T_cn_cnm1",
    );
    // A chain with a gap, and a camera without its pose.
    let error = changed(&file, "cam1:", "cam7:", KalibrCamchain);
    assert!(
        matches!(&error, InterchangeError::MissingKey { key, .. } if key == "cam1"),
        "{error}"
    );
    let error = changed(&file, "T_cn_cnm1", "T_other", KalibrCamchain);
    assert!(
        matches!(&error, InterchangeError::MissingKey { key, .. } if key == "cam1.T_cn_cnm1"),
        "{error}"
    );
    // `equi` is the wiki's name of the same model.
    let equi = file.text.replace("equidistant", "equi") + "note: x\n";
    let import = read(&[InterchangeFile::new("c.yaml", equi)], KalibrCamchain);
    assert_eq!(
        lens(&import, 1).projection.kind(),
        ProjectionKind::Equidistant
    );
    assert_eq!(import.omitted.last().unwrap(), "note");

    let new = InterchangeImportOptions::new;
    let error = import_seed(&[file.clone(), file.clone()], KalibrCamchain, &new()).unwrap_err();
    assert!(
        matches!(error, InterchangeError::OneFile { given: 2 }),
        "{error}"
    );
    let mm = new().with_translation_unit(TranslationUnit::Millimetre);
    let error = import_seed(&[file], KalibrCamchain, &mm).unwrap_err();
    assert!(
        matches!(error, InterchangeError::Contradiction { .. }),
        "{error}"
    );
}

// ── JSON ────────────────────────────────────────────────────────────────────

#[test]
fn the_types_round_trip_in_json() {
    let files = write(single(&plain()).as_ref(), &["left"], RosCameraInfo).unwrap();
    let text = serde_json::to_string(&files).unwrap();
    assert_eq!(
        serde_json::from_str::<InterchangeFiles>(&text).unwrap(),
        files
    );

    let import = read(&files.files, RosCameraInfo);
    let value = serde_json::to_value(&import).unwrap();
    let back: ImportedSeed = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(serde_json::to_value(&back).unwrap(), value);

    let options = InterchangeImportOptions::new()
        .with_camera_ids(ids(&["a"]))
        .with_image_sizes(vec![[2, 3]])
        .with_projection(ProjectionKind::Equidistant)
        .with_translation_unit(TranslationUnit::Millimetre);
    let value = serde_json::to_value(&options).unwrap();
    assert_eq!(
        value,
        json!({
            "camera_ids": ["a"],
            "image_sizes": [[2, 3]],
            "projection": "equidistant",
            "translation_unit": "mm",
        })
    );
    assert_eq!(
        serde_json::from_value::<InterchangeImportOptions>(value).unwrap(),
        options
    );
    assert_eq!(
        serde_json::from_str::<InterchangeImportOptions>("{}").unwrap(),
        InterchangeImportOptions::default()
    );
    assert!(serde_json::from_str::<InterchangeImportOptions>(r#"{"unit": "mm"}"#).is_err());
    assert_eq!(
        serde_json::to_value(InterchangeFormat::ALL).unwrap(),
        json!(["opencv", "ros", "kalibr"])
    );
    assert_eq!(
        serde_json::to_value(InterchangeExportOptions::new()).unwrap(),
        json!({})
    );
}
