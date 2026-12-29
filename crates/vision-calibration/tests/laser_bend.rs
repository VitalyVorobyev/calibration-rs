//! The bend of a laser's sheet, estimated against its true shape.
//!
//! The data come from the light itself: a fan of rays from the laser's apex
//! on a circular cone, each traced to the target (through a cover, refracted
//! by Snell's law, where there is one) and seen by the camera. Nothing of it
//! uses the library's own form of the bent sheet.

#![allow(missing_docs)]

mod common;

use common::laser_sheet::*;
use common::{gauss, scatter_over_stated};
use nalgebra::{Rotation3, Vector3};
use vision_calibration::common::CalibratedCameras;
use vision_calibration::core::{LaserBend, LaserPlane, PointCovariance, Pt3};
use vision_calibration::laserline_device::LaserlineDeviceProblem;
use vision_calibration::mvg::laser::{LaserObservation, triangulate_laser};
use vision_calibration::mvg::types::Captures;
use vision_calibration::optim::{LaserlineResidualType, RobustLoss, SolverBackend};
use vision_calibration::rig_handeye_laserline::{
    RigHandeyeLaserlineConfig, RigHandeyeLaserlineProblem,
};
use vision_calibration::rig_laserline_device::{
    RigLaserlineDeviceConfig, RigLaserlineDeviceExport, RigLaserlineDeviceProblem,
};
use vision_calibration::session::CalibrationSession;

/// On noise-free data the fit finds the bent sheet to within 50 nanometres, for
/// both signs, a small and a large bend, the line on the target, on its
/// cover and on the pattern under it, both laser residuals and both solver
/// backends; a plane leaves tens of micrometres.
#[test]
fn the_fit_recovers_a_bent_sheet() {
    for surface in SURFACES {
        for coning in [0.005, -0.020] {
            let fans = fans(coning);
            let dataset = rig_dataset(&fans, surface, 0..VIEWS, 0.0, 0);
            let flat = calibrate_rig(
                dataset.clone(),
                upstream(surface, 0..VIEWS),
                rig_config(false),
            )
            .unwrap();
            assert!(flat.laser_planes_cam.iter().all(|p| p.bend().is_none()));
            for residual in [
                LaserlineResidualType::LineDistNormalized,
                LaserlineResidualType::PointToPlane,
            ] {
                for backend in [SolverBackend::TinySolver, SolverBackend::Factrs] {
                    let case = format!("{surface:?} {coning} {residual:?} {backend:?}");
                    let mut config = rig_config(true);
                    config.optimize.laser_residual_type = residual;
                    config.solver.backend = backend;
                    let export =
                        calibrate_rig(dataset.clone(), upstream(surface, 0..VIEWS), config)
                            .unwrap();
                    let covariance = export.uncertainty.covariance().expect("covariance");
                    for (c, fan) in fans.iter().enumerate() {
                        let plane = &export.laser_planes_cam[c];
                        let points = sheet_points(fan, c, surface);
                        let off = distance_rms(plane, &points);
                        let plane_off = distance_rms(&flat.laser_planes_cam[c], &points);
                        assert!(off < 5e-8, "{case} cam{c}: {off} m off the sheet");
                        assert!(
                            plane_off > 2e-3 * coning.abs() * 0.15 && plane_off > 1e3 * off,
                            "{case} cam{c}: a plane is {plane_off} m off"
                        );
                        let bend = plane.bend().expect("a bend");
                        let truth = fan.bend_of(plane);
                        assert!(
                            (bend.bend_rad() - truth).abs() < 2e-4 * truth.abs(),
                            "{case} cam{c}: {} for {truth}",
                            bend.bend_rad()
                        );
                        assert_eq!(bend.apex(), fan.apex);
                        let label = format!("cam{c}.plane.bend");
                        assert!(covariance.std_dev(&label).is_some(), "{label}");
                        // The rig-frame plane is the same sheet.
                        let rig_se3_cam = export.cam_se3_rig[c].inverse();
                        let in_rig: Vec<Pt3> = points.iter().map(|p| rig_se3_cam * p).collect();
                        let off = distance_rms(&export.laser_planes_rig[c], &in_rig);
                        assert!(off < 5e-8, "{case} cam{c}: {off} m off in the rig frame");
                    }
                }
            }
        }
    }
}

/// The export's diagnostics follow the bent sheet: no residual on
/// noise-free data, and the traced laser line runs through the pixels.
#[test]
fn the_residuals_and_the_traced_line_follow_the_bend() {
    for surface in SURFACES {
        let fans = fans(0.02);
        let dataset = rig_dataset(&fans, surface, 0..VIEWS, 0.0, 0);
        let export = calibrate_rig(dataset, upstream(surface, 0..VIEWS), rig_config(true)).unwrap();
        for stats in &export.per_cam_stats {
            assert!(stats.mean_laser_error < 1e-5, "{}", stats.mean_laser_error);
        }
        let residuals = &export.diagnostics.per_feature_residuals;
        assert_eq!(residuals.laser_lines.len(), VIEWS * CAMERAS);
        for r in &residuals.laser {
            assert!(r.residual_m.unwrap().abs() < 1e-8, "{r:?}");
            assert!(r.residual_px.unwrap().abs() < 1e-4, "{r:?}");
            let line = residuals
                .laser_lines
                .iter()
                .find(|l| l.view == r.view && l.camera == r.camera)
                .unwrap();
            let [u, v] = r.observed_px;
            // The line runs along the image's columns or rows; interpolate
            // its samples at the pixel.
            let nearest = line
                .points_px
                .windows(2)
                .map(|s| {
                    let (a, b) = (s[0], s[1]);
                    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                    let t = ((u - a[0]) * dx + (v - a[1]) * dy) / (dx * dx + dy * dy);
                    let t = t.clamp(0.0, 1.0);
                    (u - a[0] - t * dx).hypot(v - a[1] - t * dy)
                })
                .fold(f64::INFINITY, f64::min);
            assert!(nearest < 0.02, "{surface:?} {r:?}: {nearest} px off");
        }
    }
}

/// Laser points measured with the calibration lie on the lit points.
#[test]
fn triangulation_measures_on_the_bent_sheet() {
    let fans = fans(0.02);
    let surface = Surface::Target;
    let dataset = rig_dataset(&fans, surface, 0..VIEWS, 0.0, 0);
    let export = calibrate_rig(dataset, upstream(surface, 0..VIEWS), rig_config(true)).unwrap();
    let rig = export.calibrated_rig().unwrap();
    let noise = PointCovariance::isotropic(0.1).unwrap();
    for (c, fan) in fans.iter().enumerate() {
        let (points, pixels) = laser_line(fan, c, 3, surface);
        let observations: Vec<LaserObservation> = pixels
            .iter()
            .map(|px| LaserObservation::new(0, c, *px, noise))
            .collect();
        let found = triangulate_laser(&rig, Captures::Rig, &observations).unwrap();
        for (p, truth) in found.points.iter().zip(&points) {
            let truth = cam_se3_rig()[c].inverse() * truth;
            let off = (p.point - truth).norm();
            assert!(off < 1e-8, "camera {c}: {off} m");
        }
    }
}

/// The camera, the poses and the bent sheet of a single camera's
/// calibration, on both backends.
#[test]
fn a_laserline_device_estimates_the_bend_with_its_camera() {
    let surface = Surface::Target;
    let fan = Fan::new(APEXES[0], 0.01);
    for backend in [SolverBackend::TinySolver, SolverBackend::Factrs] {
        let mut config = device_config(true);
        config.solver.backend = backend;
        let export = calibrate_device(device_dataset(&fan, surface, 0.0, 0), config);
        let points = sheet_points(&fan, 0, surface);
        let off = distance_rms(&export.laser_plane, &points);
        assert!(off < 1e-7, "{backend:?}: {off} m off the sheet");
        assert!((export.camera.intrinsics.fx - 1050.0).abs() < 1e-2);
        let covariance = export.uncertainty.covariance().unwrap();
        assert!(covariance.std_dev("plane.bend").unwrap() > 0.0);
        assert!(export.calibrated_rig().is_ok());
    }
}

/// On data of a true plane the bend is zero within its σ, the plane stays
/// where the plane-only fit puts it, and pixels the fit did not use are not
/// closer to the bent sheet than to the true plane: the bend takes up no
/// noise that a held-out check would credit it for.
#[test]
fn the_bend_has_no_gain_on_a_plane() {
    const SIGMA: f64 = 0.3;
    let fans = fans(0.0);
    let train = 0..7;
    for surface in SURFACES {
        for seed in 1..=3 {
            let run = |bend| {
                calibrate_rig(
                    rig_dataset(&fans, surface, train.clone(), SIGMA, seed),
                    upstream(surface, train.clone()),
                    rig_config(bend),
                )
                .unwrap()
            };
            let (plain, bent) = (run(false), run(true));
            let covariance = bent.uncertainty.covariance().unwrap();
            for (c, fan) in fans.iter().enumerate() {
                let plane = &bent.laser_planes_cam[c];
                let kappa = plane.bend().unwrap().bend_rad();
                let sigma = covariance.std_dev(&format!("cam{c}.plane.bend")).unwrap();
                assert!(kappa.abs() < 3.5 * sigma, "{surface:?}: {kappa} ± {sigma}");
                // Held-out light, moved off the sheet as a pixel's noise
                // moves it.
                let mut light = Vec::new();
                for v in train.end..VIEWS {
                    for (i, p) in laser_line(fan, c, v, surface).0.iter().enumerate() {
                        let key = (seed << 40) + (v * 1000 + i) as u64;
                        light.push(p + fan.axis * (SIGMA * 6e-5 * gauss(key)));
                    }
                }
                let truth = rms(light.iter().map(|p| {
                    let q = p.coords - Vector3::from(fan.apex);
                    fan.axis.dot(&q)
                }));
                let held_out = distance_rms(plane, &light);
                assert!(
                    held_out > 0.99 * truth,
                    "{surface:?} cam{c}: {held_out} below the noise's {truth}"
                );
                let points = sheet_points(fan, c, surface);
                let moved = distance_rms(&plane.clone().without_bend(), &points);
                let plain = distance_rms(&plain.laser_planes_cam[c], &points);
                assert!(
                    moved < plain + 1.5e-6,
                    "{surface:?} cam{c}: the plane is {moved} m off, was {plain}"
                );
            }
        }
    }
}

/// A reader that knows only the plane measures as well with a bent
/// calibration's plane as with a plane-only one: the bend is given with the
/// plane closest to the sheet, and its estimate barely moves with the
/// plane's.
#[test]
fn the_plane_beside_a_bend_is_the_plane_only_fit() {
    for surface in SURFACES {
        let fans = fans(0.02);
        let dataset = rig_dataset(&fans, surface, 0..VIEWS, 0.05, 5);
        let run = |bend| {
            calibrate_rig(
                dataset.clone(),
                upstream(surface, 0..VIEWS),
                rig_config(bend),
            )
            .unwrap()
        };
        let (flat, bent) = (run(false), run(true));
        let covariance = bent.uncertainty.covariance().unwrap();
        for (c, fan) in fans.iter().enumerate() {
            let points = sheet_points(fan, c, surface);
            let stripped = bent.laser_planes_cam[c].clone().without_bend();
            let best = distance_rms(&flat.laser_planes_cam[c], &points);
            let beside = distance_rms(&stripped, &points);
            let apart = rms(points
                .iter()
                .map(|p| stripped.point_distance(p) - flat.laser_planes_cam[c].point_distance(p)));
            let at = |name: &str| covariance.index(&format!("cam{c}.plane.{name}")).unwrap();
            let bend = at("bend");
            let correlation = ["nx", "ny", "nz", "d"]
                .iter()
                .map(|name| {
                    let i = at(name);
                    let cov = &covariance.covariance;
                    (cov[i][bend] / (cov[i][i] * cov[bend][bend]).sqrt()).abs()
                })
                .fold(0.0, f64::max);
            eprintln!(
                "{surface:?} cam{c}: plane-only fit {:.1} µm off the sheet, the bend's plane \
                 {:.1} µm, {:.1} µm apart; largest correlation {correlation:.2}",
                best * 1e6,
                beside * 1e6,
                apart * 1e6
            );
            assert!(beside < 1.05 * best, "{beside} vs {best}");
            assert!(apart < 0.3 * best, "{apart} vs {best}");
            assert!(correlation < 0.5, "{correlation}");
        }
    }
}

/// A third of the line in three of ten views is a mix of the pattern's line and
/// the one on the cover's top. The default Huber loss is pulled along; an
/// arctan loss that turns at 0.3 px (its scale is squared) is not, once the bend
/// is estimated.
#[test]
fn an_arctan_loss_leaves_out_a_section_on_another_surface() {
    let fans = fans(0.012);
    let mut data = rig_dataset(&fans, Surface::Pattern, 0..VIEWS, 0.1, 5);
    for v in [1, 4, 7] {
        for (c, fan) in fans.iter().enumerate() {
            let (_, pattern) = laser_line(fan, c, v, Surface::Pattern);
            let (_, top) = laser_line(fan, c, v, Surface::CoverTop);
            assert_eq!(pattern.len(), top.len());
            let pixels = data.views[v].laser_pixels[c].as_mut().unwrap();
            for i in 0..pixels.len() / 3 {
                pixels[i] += (top[i] - pattern[i]) * 0.6;
            }
        }
    }
    let error = |loss: Option<RobustLoss>| {
        let mut config = rig_config(true);
        if let Some(loss) = loss {
            config.optimize.laser_loss = loss;
        }
        let views = upstream(Surface::Pattern, 0..VIEWS);
        let export = calibrate_rig(data.clone(), views, config).unwrap();
        [0, 1].map(|c| {
            let points = sheet_points(&fans[c], c, Surface::Pattern);
            distance_rms(&export.laser_planes_cam[c], &points)
        })
    };
    let huber = error(None);
    let arctan = error(Some(RobustLoss::Arctan { scale: 0.09 }));
    for c in 0..CAMERAS {
        assert!(arctan[c] < 12e-6, "camera {c}: {:e}", arctan[c]);
        assert!(huber[c] > 3.0 * arctan[c], "camera {c}: {:e}", huber[c]);
    }
}

/// An apex wrong by 5 mm in any direction moves the measured points by
/// micrometres.
#[test]
fn a_roughly_known_apex_serves() {
    let fans = fans(0.01);
    let surface = Surface::Target;
    let dataset = rig_dataset(&fans, surface, 0..VIEWS, 0.0, 0);
    for axis in 0..3 {
        let mut config = rig_config(true);
        for apex in &mut config.laser_apexes_cam {
            apex[axis] += 0.005;
        }
        let export = calibrate_rig(dataset.clone(), upstream(surface, 0..VIEWS), config).unwrap();
        for (c, fan) in fans.iter().enumerate() {
            let points = sheet_points(fan, c, surface);
            let off = distance_rms(&export.laser_planes_cam[c], &points);
            eprintln!("apex 5 mm off along {axis}, cam{c}: {:.2} µm", off * 1e6);
            assert!(off < 3e-6, "axis {axis}, cam{c}: {off} m");
        }
    }
}

/// What the option needs and where it does not apply is an error, before any
/// solve where the config decides it.
#[test]
fn a_bend_is_refused_where_it_cannot_be_estimated() {
    let mut config = rig_config(true);
    config.laser_apexes_cam.clear();
    let mut session = CalibrationSession::<RigLaserlineDeviceProblem>::new();
    let err = session.set_config(config).unwrap_err().to_string();
    assert!(
        err.contains("laser_apexes_cam") && err.contains("estimate_bend"),
        "{err}"
    );

    let mut session = CalibrationSession::<LaserlineDeviceProblem>::new();
    let mut config = device_config(true);
    config.laser_apex = None;
    let err = session.set_config(config).unwrap_err().to_string();
    assert!(
        err.contains("laser_apex") && err.contains("estimate_bend"),
        "{err}"
    );
    let mut config = device_config(true);
    config.optimize.fix_plane = true;
    let err = session.set_config(config).unwrap_err().to_string();
    assert!(err.contains("fix_plane"), "{err}");

    let mut config = RigHandeyeLaserlineConfig::default();
    config.laserline.laser_apexes_cam = APEXES.to_vec();
    config.laserline.optimize.estimate_bend = true;
    let mut session = CalibrationSession::<RigHandeyeLaserlineProblem>::new();
    let err = session.set_config(config).unwrap_err().to_string();
    assert!(err.contains("laserline.optimize.estimate_bend"), "{err}");

    // A fan 8° wide: the bend is not told from none, and the error names the
    // camera it is of. 14° serves.
    let (narrow, wide) = (4.0_f64.to_radians(), 7.0_f64.to_radians());
    let surface = Surface::Target;
    let run = |halves: [f64; CAMERAS]| {
        let mut fans = fans(0.01);
        for (fan, half) in fans.iter_mut().zip(halves) {
            fan.half = half;
        }
        calibrate_rig(
            rig_dataset(&fans, surface, 0..VIEWS, 0.3, 1),
            upstream(surface, 0..VIEWS),
            rig_config(true),
        )
    };
    for (halves, camera) in [([narrow, wide], "camera 0:"), ([wide, narrow], "camera 1:")] {
        let err = run(halves).unwrap_err();
        assert!(
            err.contains(camera) && err.contains("do not determine a bend"),
            "{err}"
        );
    }
    run([wide; CAMERAS]).unwrap();
}

/// The flag is absent from a config that does not set it, and a bent
/// calibration survives JSON.
#[test]
fn the_wire_format_has_a_bend_only_when_there_is_one() {
    let default = serde_json::to_value(RigLaserlineDeviceConfig::default()).unwrap();
    assert!(default["optimize"].get("estimate_bend").is_none());
    let config = serde_json::to_value(rig_config(true)).unwrap();
    assert_eq!(config["optimize"]["estimate_bend"], true);
    let back: RigLaserlineDeviceConfig = serde_json::from_value(config).unwrap();
    assert!(back.optimize.estimate_bend);

    let surface = Surface::Target;
    let run = |bend| {
        let dataset = rig_dataset(&fans(0.01), surface, 0..VIEWS, 0.1, 1);
        let export = calibrate_rig(dataset, upstream(surface, 0..VIEWS), rig_config(bend)).unwrap();
        serde_json::to_value(export).unwrap()
    };
    assert!(run(false)["laser_planes_cam"][0].get("bend").is_none());
    let bent = run(true);
    assert_eq!(bent["laser_planes_cam"][1]["bend"]["apex"][1], APEXES[1][1]);
    let back: RigLaserlineDeviceExport = serde_json::from_value(bent.clone()).unwrap();
    assert_eq!(serde_json::to_value(back).unwrap(), bent);
}

/// A seeded plane is only a start: its bend is estimated anew, or dropped
/// when the fit is of a plane. A held plane keeps its bend.
#[test]
fn a_seeds_bend_is_held_with_its_plane() {
    use vision_calibration::laserline_device::{DeviceManualInit, step_init_with_seed};
    let fan = Fan::new(APEXES[0], 0.01);
    let surface = Surface::Target;
    let dataset = device_dataset(&fan, surface, 0.0, 0);
    let bent = calibrate_device(dataset.clone(), device_config(true));
    let run = |fix_plane: bool| {
        let mut config = device_config(false);
        config.optimize.fix_plane = fix_plane;
        let mut session = CalibrationSession::<LaserlineDeviceProblem>::new();
        session.set_config(config).unwrap();
        session.set_input(dataset.clone()).unwrap();
        let mut seed = DeviceManualInit::default();
        seed.laser_plane = Some(bent.laser_plane.clone());
        step_init_with_seed(&mut session, seed, None).unwrap();
        vision_calibration::laserline_device::step_optimize(&mut session, None).unwrap();
        session.export().unwrap()
    };
    let held = run(true);
    let (a, b) = (
        held.laser_plane.bend().unwrap(),
        bent.laser_plane.bend().unwrap(),
    );
    assert_eq!(a.bend_rad(), b.bend_rad());
    let covariance = held.uncertainty.covariance().unwrap();
    assert!(covariance.fixed.iter().any(|l| l == "plane.bend"));
    assert!(run(false).laser_plane.bend().is_none());
}

/// The stated σ of the bend, of the plane and of measured points match
/// their scatter over 300 calibrations of the rig, whose upstream
/// calibration is itself off by its stated σ.
#[test]
#[ignore = "Monte-Carlo gate; run in release with --ignored"]
fn the_bends_sigma_matches_monte_carlo() {
    const TRIALS: u64 = 300;
    const SIGMA: f64 = 0.3;
    for (surface, coning) in [(Surface::Target, 0.01), (Surface::Pattern, -0.005)] {
        let fans = fans(coning);
        let uncertain = UncertainUpstream::new();
        // Points along the line of a view: the middle, and both ends, where
        // the bend weighs most.
        let places = [2usize, 10, 20, 30, 38];
        let mut kappa = vec![(Vec::new(), Vec::new()); CAMERAS];
        let mut offset = vec![(Vec::new(), Vec::new()); CAMERAS];
        let mut depth = vec![(Vec::new(), Vec::new()); CAMERAS * places.len()];
        for trial in 0..TRIALS {
            let mut config = rig_config(true);
            // The stated σ is the least-squares one.
            config.optimize.laser_loss = RobustLoss::None;
            let export = calibrate_rig(
                rig_dataset(&fans, surface, 0..VIEWS, SIGMA, trial + 1),
                uncertain.draw(upstream(surface, 0..VIEWS), trial),
                config,
            )
            .unwrap();
            let covariance = export.uncertainty.covariance().unwrap();
            let rig = export.calibrated_rig().unwrap();
            for (c, fan) in fans.iter().enumerate() {
                let plane = &export.laser_planes_cam[c];
                let sign = plane.normal().dot(&fan.axis).signum();
                let var = |l: &str| {
                    covariance
                        .std_dev(&format!("cam{c}.plane.{l}"))
                        .unwrap()
                        .powi(2)
                };
                kappa[c].0.push(sign * plane.bend().unwrap().bend_rad());
                kappa[c].1.push(var("bend"));
                offset[c].0.push(sign * plane.distance());
                offset[c].1.push(var("d"));
                // Pixels of the bare target at view 4, exact: the scatter is
                // the calibration's share.
                let noise = PointCovariance::isotropic(1e-9).unwrap();
                for (i, place) in places.iter().enumerate() {
                    let phi = HALF_FAN * (*place as f64 / 20.0 - 1.0);
                    let pose = cam_se3_rig()[c] * rig_se3_target()[4];
                    let (_, px) = fan.lit(&cameras()[c], &pose, Surface::Target, phi);
                    let observation = [LaserObservation::new(0, c, px, noise)];
                    let found = triangulate_laser(&rig, Captures::Rig, &observation).unwrap();
                    let slot = &mut depth[c * places.len() + i];
                    slot.0.push(found.points[0].point.z);
                    slot.1.push(found.point_covariance(0).unwrap()[(2, 2)]);
                }
            }
        }
        let ratios = |slots: &[(Vec<f64>, Vec<f64>)]| -> Vec<f64> {
            slots
                .iter()
                .map(|(v, s)| scatter_over_stated(v, s))
                .collect()
        };
        let (k, d, z) = (ratios(&kappa), ratios(&offset), ratios(&depth));
        eprintln!(
            "{surface:?}, {TRIALS} calibrations: scatter over stated σ of the bend {k:.3?}, of \
             the plane's distance {d:.3?}, of the depth along the line {z:.3?}; σ of the bend \
             {:.3} mrad, of the depth {:.1} µm",
            1e3 * (kappa[0].1.iter().sum::<f64>() / TRIALS as f64).sqrt(),
            1e6 * (depth[0].1.iter().sum::<f64>() / TRIALS as f64).sqrt(),
        );
        // 300 trials resolve a ratio to 4 %: three of that.
        for ratio in k.iter().chain(&d).chain(&z) {
            assert!((0.88..1.12).contains(ratio), "{surface:?}: {ratio}");
        }
        for (c, fan) in fans.iter().enumerate() {
            let mean = kappa[c].0.iter().sum::<f64>() / TRIALS as f64;
            let sigma = (kappa[c].1.iter().sum::<f64>() / TRIALS as f64).sqrt();
            let truth = fan.coning.sin();
            assert!(
                (mean - truth).abs() < 0.25 * sigma + 1e-3 * truth.abs(),
                "{surface:?} cam{c}: mean {mean}, true {truth}, σ {sigma}"
            );
        }
    }
}

/// A bend is measured from the wire format alone.
#[test]
fn a_plane_read_from_json_measures_the_bent_sheet() {
    let bend = LaserBend::new(APEXES[0], [0.0, 0.0, 0.97], 0.01).unwrap();
    let plane = LaserPlane::new(Vector3::y(), -0.1)
        .unwrap()
        .with_bend(bend)
        .unwrap();
    let back: LaserPlane = serde_json::from_str(&serde_json::to_string(&plane).unwrap()).unwrap();
    let ray = Rotation3::from_euler_angles(0.0, 0.3, 0.0) * Vector3::new(0.0, 0.5, 1.0);
    let p = back.intersect(&Pt3::origin(), &ray).unwrap();
    assert!((p.y - 0.1).abs() > 1e-5);
    assert_eq!(plane.intersect(&Pt3::origin(), &ray), Some(p));
}
