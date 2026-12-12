use std::path::Path;
use std::sync::{Arc, Mutex};

use super::*;
use crate::dataset_runner::CalibrationExport;
use vision_calibration_core::{BrownConrady5, FxFyCxCy};
use vision_calibration_detect::Feature;

/// A synthetic planar calibration of a 9 × 7 board at the image positions
/// `at` (1280 × 960, depth `z`), corners with 0.1 px noise.
fn planar(at: &[[f64; 2]], z: f64) -> CalibrationExport {
    use crate::planar_intrinsics::{PlanarIntrinsicsProblem, run_calibration};
    use crate::session::CalibrationSession;
    use nalgebra::{Rotation3, Translation3, Vector3};
    use vision_calibration_core::{
        Iso3, PlanarDataset, View, make_pinhole_camera, synthetic::planar,
    };
    let camera = make_pinhole_camera(
        FxFyCxCy {
            fx: 1000.0,
            fy: 1000.0,
            cx: 640.0,
            cy: 480.0,
        },
        BrownConrady5 {
            k1: -0.1,
            k2: 0.02,
            k3: 0.0,
            p1: 0.0,
            p2: 0.0,
            iters: 8,
        },
    );
    let poses: Vec<Iso3> = at
        .iter()
        .enumerate()
        .map(|(i, [u, v])| {
            let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
            let r = Rotation3::from_euler_angles(0.35 * sign, 0.3 * sign, 0.0);
            let ray = Vector3::new((u - 640.0) / 1000.0, (v - 480.0) / 1000.0, 1.0);
            let centre = Vector3::new(0.12, 0.09, 0.0);
            Iso3::from_parts(Translation3::from(ray * z - r * centre), r.into())
        })
        .collect();
    let board = planar::grid_points(9, 7, 0.03);
    let mut k = 0u32;
    let views = planar::project_views_all(&camera, &board, &poses)
        .expect("every corner projects")
        .into_iter()
        .map(|mut view| {
            for p in &mut view.points_2d {
                k = k.wrapping_add(1);
                // A deterministic ±0.1 px pattern.
                p.x += 0.1 * f64::from(k % 7) / 3.0 - 0.1;
                p.y += 0.1 * f64::from(k % 5) / 2.0 - 0.1;
            }
            View::without_meta(view)
        })
        .collect();
    let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
    session
        .set_input(PlanarDataset::new(views).expect("views"))
        .expect("input");
    run_calibration(&mut session).expect("calibration");
    CalibrationExport::PlanarIntrinsics(session.export().expect("export"))
}

const SIZE: [[u32; 2]; 1] = [[1280, 960]];

/// Board positions over the whole image: a trusted lens.
fn spread() -> Vec<[f64; 2]> {
    let mut at = Vec::new();
    for v in [200.0, 380.0, 580.0, 760.0] {
        for u in [260.0, 450.0, 640.0, 830.0, 1020.0] {
            at.push([u, v]);
        }
    }
    at
}

/// The same positions bunched in one corner: the coverage check fails.
fn bunched() -> Vec<[f64; 2]> {
    spread()
        .iter()
        .map(|[u, v]| [190.0 + 0.2 * (u - 260.0), 190.0 + 0.2 * (v - 200.0)])
        .collect()
}

fn calibration(export: CalibrationExport) -> DatasetCalibration {
    DatasetCalibration {
        export,
        image_sizes: SIZE.to_vec(),
        usable_views: 20,
        total_views: 20,
        rejected: Vec::new(),
        first_pass: None,
    }
}

/// The export as JSON, to compare two results.
fn json(run: &DatasetCalibration) -> serde_json::Value {
    serde_json::to_value(&run.export).unwrap()
}

/// A run control that records the steps reported.
fn recording() -> (RunControl, Arc<Mutex<Vec<&'static str>>>) {
    let steps = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&steps);
    let control = RunControl::new().with_observer(move |p| {
        if let Progress::Step { name, .. } = p {
            log.lock().unwrap().push(name);
        }
    });
    (control, steps)
}

/// Views over the whole image give a trusted lens; views bunched in one
/// corner fail the coverage check, and the camera keeps its plain
/// detections with the failed checks recorded.
#[test]
fn a_first_calibration_failing_its_checks_is_not_detected_through() {
    let thresholds = QualityThresholds::default();
    let export = planar(&spread(), 0.5);
    let (lenses, record) = second_pass_lenses(&export, &SIZE, &thresholds).unwrap();
    assert!(lenses[0].is_some(), "{:?}", record.cameras[0].fallback);
    assert_eq!(record.cameras[0].features, 20 * 63);
    assert!(record.cameras[0].rms_px.is_some_and(|r| r > 0.0 && r < 0.2));
    assert!(record.detection_lens(0).is_some());

    let export = planar(&bunched(), 1.1);
    let (lenses, record) = second_pass_lenses(&export, &SIZE, &thresholds).unwrap();
    assert!(lenses[0].is_none());
    assert!(record.detection_lens(0).is_none());
    match &record.cameras[0].fallback {
        Some(LensFallback::QualityFailed { checks }) => {
            assert!(checks.contains(&CheckKind::FeatureCoverage), "{checks:?}");
        }
        other => panic!("expected a quality fallback, got {other:?}"),
    }
}

/// Every camera falls back: no second detection or calibration, no second
/// step, and the result is the first calibration itself.
#[test]
fn with_every_camera_falling_back_the_result_is_the_first_calibration() {
    let first = calibration(planar(&bunched(), 1.1));
    let plain = json(&first);
    let (control, steps) = recording();
    let run = after_first_pass(
        first,
        &QualityThresholds::default(),
        &ConvertOptions::default(),
        &control,
        |_| panic!("no second pass"),
    )
    .unwrap();
    assert_eq!(json(&run), plain);
    let record = run.first_pass.expect("a record");
    assert!(record.cameras[0].fallback.is_some());
    assert!(record.second_pass_error.is_none());
    assert!(steps.lock().unwrap().is_empty());
}

/// The second calibration is the result, from detections through the
/// trusted camera's lens, and its masks' matches are the options' after.
#[test]
fn a_second_calibration_is_the_result() {
    let first = calibration(planar(&spread(), 0.5));
    let second = planar(&bunched(), 1.1);
    let expected = serde_json::to_value(&second).unwrap();
    let mut options = ConvertOptions::default();
    let image = Path::new("a.png");
    options.mask_points(0, image, &[[0.03, 0.0, 0.0]]);
    let (control, steps) = recording();
    let run = after_first_pass(
        first,
        &QualityThresholds::default(),
        &options,
        &control,
        |through| {
            assert!(through.lens(0).is_some());
            through.kept_features(0, image, &[Feature::new([0.0, 0.0], [0.03, 0.0, 0.0])]);
            Ok(calibration(second))
        },
    )
    .unwrap();
    assert_eq!(json(&run), expected);
    let record = run.first_pass.expect("a record");
    assert!(record.second_pass_error.is_none());
    assert!(record.detection_lens(0).is_some());
    assert_eq!(*steps.lock().unwrap(), [SECOND_PASS_STEP]);
    assert_eq!(
        options.point_matched(0, image, &[0.03, 0.0, 0.0]),
        Some(true)
    );
}

/// A second calibration that fails leaves the first as the result: the
/// record names the error, no camera's result detection went through a
/// lens, and the options keep the first detection's matches.
#[test]
fn a_failed_second_calibration_keeps_the_first() {
    let first = calibration(planar(&spread(), 0.5));
    let plain = json(&first);
    let mut options = ConvertOptions::default();
    let image = Path::new("a.png");
    options.mask_points(0, image, &[[0.03, 0.0, 0.0]]);
    options.kept_features(0, image, &[Feature::new([0.0, 0.0], [0.03, 0.0, 0.0])]);
    let run = after_first_pass(
        first,
        &QualityThresholds::default(),
        &options,
        &RunControl::new(),
        |through| {
            through.kept_features(0, image, &[]);
            Err(CalibrateDatasetError::Run(
                RunError::InsufficientUsableViews {
                    camera_id: "cam0".into(),
                    usable: 2,
                    total: 20,
                },
            ))
        },
    )
    .unwrap();
    assert_eq!(json(&run), plain);
    let record = run.first_pass.expect("a record");
    let error = record.second_pass_error.as_deref().expect("the error");
    assert!(error.contains("2/20"), "{error}");
    assert!(record.cameras[0].fallback.is_none());
    assert!(record.detection_lens(0).is_none());
    assert_eq!(
        options.point_matched(0, image, &[0.03, 0.0, 0.0]),
        Some(true)
    );
}

/// Cancelling the second pass cancels the run.
#[test]
fn a_cancelled_second_pass_cancels_the_run() {
    let first = calibration(planar(&spread(), 0.5));
    let run = after_first_pass(
        first,
        &QualityThresholds::default(),
        &ConvertOptions::default(),
        &RunControl::new(),
        |_| Err(CalibrateDatasetError::Cancelled),
    );
    assert!(matches!(run, Err(CalibrateDatasetError::Cancelled)));
}

/// The record a project run stores reads back as written, the second
/// pass's error and each camera's fallback included.
#[test]
fn the_record_round_trips() {
    let export = planar(&bunched(), 1.1);
    let (_, mut record) =
        second_pass_lenses(&export, &SIZE, &QualityThresholds::default()).unwrap();
    record.second_pass_error = Some("too few views".into());
    let text = serde_json::to_string(&record).unwrap();
    let back: FirstPass = serde_json::from_str(&text).unwrap();
    assert_eq!(serde_json::to_string(&back).unwrap(), text);
    assert_eq!(back.cameras[0].fallback, record.cameras[0].fallback);
    assert_eq!(back.second_pass_error.as_deref(), Some("too few views"));
    // A record without the optional keys (as 1.1-era writers never wrote
    // one, and a run whose cameras all went through their lenses) reads.
    let bare: FirstPass = serde_json::from_value(serde_json::json!({
        "cameras": [{ "features": 3, "rms_px": null, "lens": record.cameras[0].lens }]
    }))
    .unwrap();
    assert!(bare.second_pass_error.is_none() && bare.cameras[0].fallback.is_none());
}

#[test]
fn the_refusal_names_the_entry_and_the_field() {
    let detector: DetectorSpec = serde_json::from_value(serde_json::json!({
        "ringgrid": { "distortion_aware": {} }
    }))
    .unwrap();
    let err = refuse_distortion_aware(Some(&detector), "detect_target").unwrap_err();
    assert!(err.to_string().contains("detect_target"), "{err}");
    assert_eq!(
        err.field().as_deref(),
        Some("detector.ringgrid.distortion_aware")
    );
    assert!(refuse_distortion_aware(Some(&DetectorSpec::default()), "x").is_ok());
    assert!(refuse_distortion_aware(None, "x").is_ok());
}
