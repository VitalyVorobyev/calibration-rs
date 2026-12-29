//! The check on exact scenes with a known error, and its rules on hand-made
//! crossings.

use nalgebra::Vector3;
use vision_calibration_core::Pt3;
use vision_calibration_dataset::LaserScatter;

use super::super::{QualityReport, Verdict, assess};
use super::*;
use crate::analysis::laser_snap::test_rig::{Rig, glass, move_sheet};
use crate::analysis::{LaserLine, laser_crossings};
use crate::rig_laserline_device::RigLaserlineDeviceExport;

fn limits(warn: Option<f64>, fail: Option<f64>) -> QualityThresholds {
    QualityThresholds {
        laser_crossing_warn_m: warn,
        laser_crossing_fail_m: fail,
        ..QualityThresholds::default()
    }
}

/// 100 and 200 µm.
fn usual() -> QualityThresholds {
    limits(Some(1e-4), Some(2e-4))
}

fn check_with(
    export: &RigLaserlineDeviceExport,
    thresholds: &QualityThresholds,
) -> Option<QualityCheck> {
    let report: QualityReport = assess(export, &[], thresholds).unwrap();
    let checks: Vec<QualityCheck> = report
        .checks
        .into_iter()
        .filter(|c| c.kind == CheckKind::LaserCrossing)
        .collect();
    assert!(checks.len() <= 1);
    checks.into_iter().next()
}

fn check(export: &RigLaserlineDeviceExport) -> QualityCheck {
    check_with(export, &usual()).expect("a limit is set")
}

fn covered(views: usize) -> Rig {
    Rig {
        cover: Some((glass(), LaserScatter::Pattern)),
        views,
        ..Rig::default()
    }
}

#[test]
fn without_a_limit_there_is_no_check_and_the_report_is_unchanged() {
    let export = covered(3).export();
    let default = QualityThresholds::default();
    assert_eq!(check_with(&export, &default), None);
    let report = assess(&export, &[], &default).unwrap();
    let mut with = assess(&export, &[], &usual()).unwrap();
    with.checks.retain(|c| c.kind != CheckKind::LaserCrossing);
    assert_eq!(with.checks, report.checks);

    // The new thresholds leave no trace in the JSON until they are set.
    let json = serde_json::to_value(default).unwrap();
    for field in [
        "laser_crossing_warn_m",
        "laser_crossing_fail_m",
        "min_mirror_angle_deg",
    ] {
        assert!(json.get(field).is_none(), "{field}");
    }
    let mut set = usual();
    set.min_mirror_angle_deg = 16.0;
    let json = serde_json::to_string(&set).unwrap();
    assert_eq!(
        serde_json::from_str::<QualityThresholds>(&json).unwrap(),
        set
    );
}

#[test]
fn a_good_scene_passes_and_a_moved_sheet_warns_then_fails() {
    let exact = covered(4).export();
    let good = check(&exact);
    assert_eq!(good.status, CheckStatus::Pass, "{}", good.message);
    assert_eq!(good.camera, None);
    assert!(good.subjects.is_empty());
    let measured = good.measurement.unwrap();
    assert!(measured.value < 1e-6);
    assert_eq!((measured.threshold, measured.unit), (1e-4, Unit::Metre));

    let moved = |by: f64| {
        let mut export = exact.clone();
        move_sheet(&mut export, 2, by);
        export
    };
    let warned = check(&moved(40e-6));
    assert_eq!(warned.status, CheckStatus::Warn, "{}", warned.message);
    let measured = warned.measurement.unwrap();
    assert!((1e-4..2e-4).contains(&measured.value));
    assert_eq!(measured.threshold, 1e-4);
    // Every pair of the moved laser, and no other.
    assert_eq!(
        warned.subjects,
        ["cam0/cam2", "cam1/cam2", "cam2/cam3", "cam2/cam4"]
    );

    let failed = check(&moved(120e-6));
    assert_eq!(failed.status, CheckStatus::Fail, "{}", failed.message);
    assert_eq!(failed.measurement.unwrap().threshold, 2e-4);
    assert_eq!(failed.subjects.len(), 4 + 4, "{:?}", failed.subjects);
    assert_eq!(failed.subjects[4], "view 0");
    let report = assess(&moved(120e-6), &[], &usual()).unwrap();
    assert_eq!(report.verdict, Verdict::Fail);

    // One limit alone: a warning never fails, a failure never warns.
    let only = |thresholds| check_with(&moved(120e-6), &thresholds).unwrap();
    let warn_only = only(limits(Some(1e-4), None));
    assert_eq!(warn_only.status, CheckStatus::Warn);
    assert_eq!(warn_only.subjects.len(), 4);
    assert_eq!(only(limits(None, Some(2e-4))).status, CheckStatus::Fail);
    let below = check_with(&moved(40e-6), &limits(None, Some(2e-4))).unwrap();
    assert_eq!(below.status, CheckStatus::Pass);
    assert_eq!(below.measurement.unwrap().threshold, 2e-4);
}

/// A line that one view shows 2 px off, as glare does, is named and does
/// not decide the verdict.
#[test]
fn one_bad_view_is_named_and_does_not_fail_the_check() {
    let mut export = covered(4).export();
    for record in &mut export.diagnostics.per_feature_residuals.laser {
        if (record.view, record.camera) == (2, 4) {
            record.observed_px[1] += 2.0;
        }
    }
    let check = check(&export);
    assert_eq!(check.status, CheckStatus::Pass, "{}", check.message);
    assert_eq!(check.subjects, ["view 2"]);
}

/// Cameras that look into the lasers' reflections: nothing is judged. The
/// limit decides it, not the export.
#[test]
fn crossings_near_the_mirror_direction_are_not_judged() {
    let mut export = Rig {
        mirrored: true,
        ..covered(3)
    }
    .export();
    // The tilted views turn the reflection away by up to 20° and more.
    let mut wide = usual();
    wide.min_mirror_angle_deg = 50.0;
    let blind = check_with(&export, &wide).unwrap();
    assert_eq!(blind.status, CheckStatus::NotApplicable);
    assert!(blind.message.contains("mirror"), "{}", blind.message);
    assert_eq!(blind.measurement, None);

    let mut any = usual();
    any.min_mirror_angle_deg = 0.0;
    let judged = check_with(&export, &any).unwrap();
    assert_eq!(judged.status, CheckStatus::Pass, "{}", judged.message);

    // Without a cover the apexes are only good for the angle: unstated,
    // every crossing counts.
    export = Rig {
        mirrored: true,
        ..Rig::default()
    }
    .export();
    let status = |export: &_| check_with(export, &wide).unwrap().status;
    assert_eq!(status(&export), CheckStatus::NotApplicable);
    export.laser_apexes_cam.clear();
    assert_eq!(status(&export), CheckStatus::Pass);
}

#[test]
fn what_cannot_be_judged_says_why() {
    let reason = |export: &RigLaserlineDeviceExport| {
        let check = check(export);
        assert_eq!(check.status, CheckStatus::NotApplicable);
        assert!(check.measurement.is_none() && check.subjects.is_empty());
        check.message
    };
    let export = covered(3).export();

    // An export of an earlier version.
    let mut old = export.clone();
    old.laser_apexes_cam.clear();
    assert!(reason(&old).contains("laser_apexes_cam"));

    // Cameras 0 and 3, whose lines are parallel.
    let mut parallel = export.clone();
    let laser = &mut parallel.diagnostics.per_feature_residuals.laser;
    laser.retain(|r| r.camera % 3 == 0);
    assert!(reason(&parallel).contains("no two laser lines cross on the target"));

    // Two views: one bad one would decide a pair.
    assert!(reason(&covered(2).export()).contains("3 views or more"));

    // A calibration without lasers.
    let rig: crate::rig_extrinsics::RigExtrinsicsExport =
        serde_json::from_value(serde_json::json!({
            "kind": "rig_extrinsics",
            "schema_version": 1,
            "cameras": [],
            "cam_se3_rig": [],
            "rig_se3_target": [],
            "mean_reproj_error": 0.0,
            "per_cam_reproj_errors": [],
        }))
        .unwrap();
    let check = laser_crossing(&rig, &usual()).unwrap();
    assert_eq!(check.status, CheckStatus::NotApplicable);
    assert!(
        check.message.contains("no laser lines"),
        "{}",
        check.message
    );
}

#[test]
fn the_limits_are_validated() {
    let refused = |thresholds: QualityThresholds| {
        let err = thresholds.validate().unwrap_err().to_string();
        assert!(err.contains("quality threshold"), "{err}");
    };
    for bad in [0.0, -1e-4, f64::NAN, f64::INFINITY] {
        refused(limits(Some(bad), None));
        refused(limits(None, Some(bad)));
    }
    refused(limits(Some(3e-4), Some(2e-4)));
    limits(Some(2e-4), Some(2e-4)).validate().unwrap();
    for bad in [-1.0, 181.0, f64::NAN] {
        let mut thresholds = usual();
        thresholds.min_mirror_angle_deg = bad;
        refused(thresholds);
    }
}

/// A crossing of cameras 0 and 1 with `distance_m`, seen at `mirror`
/// degrees from the reflection.
fn crossing(distance_m: f64, mirror: Option<f64>) -> LaserCrossing {
    let line = |camera: usize, along: Vector3<f64>, z: f64| {
        let points = (-50..=50)
            .map(|i| Pt3::new(0.0, 0.0, z) + along * (2e-4 * f64::from(i)))
            .collect();
        LaserLine::new(camera, points)
    };
    let lines = [
        line(0, Vector3::x(), 0.2),
        line(1, Vector3::y(), 0.2 + distance_m),
    ];
    let mut found = laser_crossings(&lines, &CrossingOptions::default()).unwrap();
    let mut crossing = found.remove(0);
    crossing.mirror_angle_deg = mirror;
    crossing
}

/// The median of an even and an odd number of views, of absolute
/// distances; crossings near the reflection count neither for the median
/// nor for the views named.
#[test]
fn a_pair_is_judged_by_the_median_of_its_absolute_distances() {
    let limits = Limits::new(&usual()).unwrap();
    let judged = |crossings: &[(f64, Option<f64>)]| {
        let crossings: Vec<_> = crossings
            .iter()
            .enumerate()
            .map(|(view, (d, mirror))| (view, crossing(*d, *mirror)))
            .collect();
        judge(&crossings, &limits, 20.0)
    };
    let far = Some(40.0);
    let odd = judged(&[(5e-5, far), (-9e-5, far), (5e-4, far)]).unwrap();
    assert!((odd.measurement.unwrap().value - 9e-5).abs() < 1e-12);
    assert_eq!(odd.status, CheckStatus::Pass);
    assert_eq!(odd.subjects, ["view 2"]);
    let even = judged(&[(5e-5, None), (-9e-5, None), (1.3e-4, None), (2e-4, None)]).unwrap();
    assert!((even.measurement.unwrap().value - 1.1e-4).abs() < 1e-12);
    assert_eq!(even.status, CheckStatus::Warn);

    let glare = judged(&[
        (1e-5, far),
        (5e-4, Some(15.0)),
        (2e-5, Some(20.0)),
        (3e-5, far),
    ]);
    let glare = glare.unwrap();
    assert!((glare.measurement.unwrap().value - 2e-5).abs() < 1e-12);
    assert!(glare.subjects.is_empty());
    assert!(glare.message.contains("1 left out"), "{}", glare.message);

    let near = judged(&[(5e-4, Some(3.0)), (5e-4, Some(8.0))]).unwrap_err();
    assert!(near.contains("every one of the 2 crossings"), "{near}");
    let few = judged(&[(5e-4, far), (1e-5, far), (1e-5, Some(3.0))]).unwrap_err();
    assert!(few.contains("3 views or more"), "{few}");
}
