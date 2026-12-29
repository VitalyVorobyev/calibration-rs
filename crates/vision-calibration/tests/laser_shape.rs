//! The shape of a laser's sheet beyond its bend, estimated against the true
//! one. The light is made as for the bend (`common::laser_sheet`), without
//! the library's own form of the sheet.

#![allow(missing_docs)]

mod common;

use common::laser_sheet::*;
use common::{gauss, scatter_over_stated};
use vision_calibration::common::CalibratedCameras;
use vision_calibration::core::{Iso3, LaserPlane, PointCovariance, Pt2, Pt3};
use vision_calibration::laserline_device::{LaserlineDeviceConfig, LaserlineDeviceProblem};
use vision_calibration::mvg::laser::{LaserObservation, triangulate_laser};
use vision_calibration::mvg::types::Captures;
use vision_calibration::optim::{LaserlineResidualType, RobustLoss, SolverBackend};
use vision_calibration::rig_handeye_laserline::{
    RigHandeyeLaserlineConfig, RigHandeyeLaserlineProblem,
};
use vision_calibration::rig_laserline_device::{
    RigLaserlineDataset, RigLaserlineDeviceConfig, RigLaserlineDeviceExport,
};
use vision_calibration::session::CalibrationSession;

/// Half the fan's angle: every line of every view shows all of it.
const HALF: f64 = 0.2;
/// A shape of the size and the orders real sheets have, radians.
const SHAPE: [f64; 7] = [0.0, 0.0, 0.0, 0.7e-3, -0.4e-3, 0.5e-3, 0.3e-3];

/// Fans with opposite bends and shapes, both seen whole in every view.
fn shaped(coning: f64, shape: &[f64]) -> Vec<Fan> {
    let mut fans = fans(coning);
    for (fan, sign) in fans.iter_mut().zip([1.0, -1.0]) {
        fan.half = HALF;
        fan.shape = shape.iter().map(|c| sign * c).collect();
    }
    fans
}

fn shape_config() -> RigLaserlineDeviceConfig {
    let mut config = rig_config(true);
    config.optimize.estimate_shape = true;
    config
}

fn calibrate(
    fans: &[Fan],
    surface: Surface,
    sigma: f64,
    seed: u64,
    config: RigLaserlineDeviceConfig,
) -> RigLaserlineDeviceExport {
    let dataset = rig_dataset(fans, surface, 0..VIEWS, sigma, seed);
    calibrate_rig(dataset, upstream(surface, 0..VIEWS), config).unwrap()
}

/// On noise-free data the fit finds the sheet to within 50 nanometres, with
/// the line on the target, on its cover and on the pattern under it, both
/// laser residuals and both solver backends; the bend alone leaves tens of
/// micrometres.
#[test]
fn the_fit_recovers_a_shaped_sheet() {
    for surface in SURFACES {
        let fans = shaped(0.01, &SHAPE);
        let bent = calibrate(&fans, surface, 0.0, 0, rig_config(true));
        for residual in [
            LaserlineResidualType::LineDistNormalized,
            LaserlineResidualType::PointToPlane,
        ] {
            for backend in [SolverBackend::TinySolver, SolverBackend::Factrs] {
                let case = format!("{surface:?} {residual:?} {backend:?}");
                let mut config = shape_config();
                config.optimize.laser_residual_type = residual;
                config.solver.backend = backend;
                let export = calibrate(&fans, surface, 0.0, 0, config);
                let covariance = export.uncertainty.covariance().expect("covariance");
                for (c, fan) in fans.iter().enumerate() {
                    for v in 0..VIEWS {
                        let seen = laser_line(fan, c, v, surface).0.len();
                        assert_eq!(seen, SAMPLES, "the whole fan is in view");
                    }
                    let plane = &export.laser_planes_cam[c];
                    let points = sheet_points(fan, c, surface);
                    let off = distance_rms(plane, &points);
                    let bend_off = distance_rms(&bent.laser_planes_cam[c], &points);
                    assert!(off < 5e-8, "{case} cam{c}: {off} m off the sheet");
                    assert!(bend_off > 2e-5, "{case} cam{c}: a bend is {bend_off} m off");
                    // The truth's own numbers, to the side of the plane's
                    // normal and with the fan's direction.
                    let shape = plane.bend().unwrap().shape().expect("a shape");
                    let side = plane.normal().dot(&fan.axis).signum();
                    assert!((shape.half_angle_rad() - HALF).abs() < 1e-3, "{case}");
                    for (k, c) in shape.coefficients_rad().iter().enumerate() {
                        let odd = if k % 2 == 0 { side } else { 1.0 };
                        let truth = fan.shape[k + 3] * side * odd;
                        assert!((c - truth).abs() < 2e-5, "{case}: {shape:?}");
                    }
                    for order in 3..=6 {
                        let label = format!("cam{c}.plane.shape{order}");
                        assert!(covariance.std_dev(&label).is_some(), "{label}");
                    }
                    let rig_se3_cam = export.cam_se3_rig[c].inverse();
                    let in_rig: Vec<Pt3> = points.iter().map(|p| rig_se3_cam * p).collect();
                    let off = distance_rms(&export.laser_planes_rig[c], &in_rig);
                    assert!(off < 5e-8, "{case} cam{c}: {off} m off in the rig frame");
                }
            }
        }
    }
}

/// The export's records follow the sheet, and points measured with the
/// calibration lie on the lit points.
#[test]
fn measuring_follows_the_shaped_sheet() {
    for surface in SURFACES {
        let fans = shaped(0.01, &SHAPE);
        let export = calibrate(&fans, surface, 0.0, 0, shape_config());
        for stats in &export.per_cam_stats {
            assert!(stats.mean_laser_error < 1e-4, "{}", stats.mean_laser_error);
        }
        for r in &export.diagnostics.per_feature_residuals.laser {
            assert!(r.residual_m.unwrap().abs() < 1e-7, "{r:?}");
        }
        let rig = export.calibrated_rig().unwrap();
        let noise = PointCovariance::isotropic(0.1).unwrap();
        for (c, fan) in fans.iter().enumerate() {
            let pose: Iso3 = cam_se3_rig()[c] * rig_se3_target()[3];
            // The bare target: light on the sheet, seen without a cover.
            for i in -10..=10 {
                let phi = HALF * f64::from(i) / 10.0;
                let (truth, px) = fan.lit(&cameras()[c], &pose, Surface::Target, phi);
                let observation = [LaserObservation::new(0, c, px, noise)];
                let found = triangulate_laser(&rig, Captures::Rig, &observation).unwrap();
                let off = (found.points[0].point - cam_se3_rig()[c].inverse() * truth).norm();
                assert!(off < 3e-7, "{surface:?} camera {c}: {off} m");
            }
        }
    }
}

/// The camera, the poses and the sheet of a single camera's calibration, on
/// both backends. The fan is that of the lines at the camera the solve starts
/// from; what the refined camera changes in it leaves a micrometre.
#[test]
fn a_laserline_device_estimates_the_shape_with_its_camera() {
    let fan = shaped(0.01, &SHAPE).swap_remove(0);
    for backend in [SolverBackend::TinySolver, SolverBackend::Factrs] {
        let mut config = shape_device_config();
        config.solver.backend = backend;
        let export = calibrate_device(device_dataset(&fan, Surface::Target, 0.0, 0), config);
        let points = sheet_points(&fan, 0, Surface::Target);
        let off = distance_rms(&export.laser_plane, &points);
        assert!(off < 3e-6, "{backend:?}: {off} m off the sheet");
        let covariance = export.uncertainty.covariance().unwrap();
        assert!(covariance.std_dev("plane.shape6").unwrap() > 0.0);
        assert!(export.calibrated_rig().is_ok());
    }
}

fn shape_device_config() -> LaserlineDeviceConfig {
    let mut config = device_config(true);
    config.optimize.estimate_shape = true;
    config
}

/// Single-camera solves from noisy lines reach their minimum: points that
/// cross the fan's ends while the camera is refined do not stop them.
#[test]
fn a_solve_with_a_free_camera_converges_at_the_fans_ends() {
    let fan = shaped(0.01, &SHAPE).swap_remove(0);
    let mut stopped = Vec::new();
    for seed in 1..=60 {
        let sigma = [0.05, 0.1, 0.3][seed as usize % 3];
        let mut data = device_dataset(&fan, Surface::Target, sigma, seed);
        // The lines end inside the sheet's own fan, where it is steep.
        for view in &mut data.views {
            let pixels = &mut view.meta.laser_pixels;
            *pixels = pixels[1..SAMPLES - 1].to_vec();
        }
        let export = calibrate_device(data, shape_device_config());
        if export.uncertainty.covariance().is_none() {
            stopped.push(seed);
        }
    }
    assert!(stopped.is_empty(), "seeds {stopped:?}");
}

/// On the light of a plane and of a cone the shape is zero within its σ,
/// pixels the fit did not use are not closer to its sheet than to the true
/// one, and over twenty calibrations the sheet is off by what the noise puts
/// in four more parameters: √2 of the bend's error, not more.
#[test]
fn the_shape_has_no_gain_on_a_bent_sheet() {
    const SIGMA: f64 = 0.3;
    let train = 0..7;
    for (surface, coning) in [
        (Surface::Target, 0.0),
        (Surface::CoverTop, 0.01),
        (Surface::Pattern, 0.01),
    ] {
        let fans = shaped(coning, &[]);
        let (mut off, mut bend_off, mut z) = (Vec::new(), Vec::new(), Vec::new());
        for seed in 1..=10 {
            let run = |config| {
                calibrate_rig(
                    rig_dataset(&fans, surface, train.clone(), SIGMA, seed),
                    upstream(surface, train.clone()),
                    config,
                )
                .unwrap()
            };
            let (bent, shaped) = (run(rig_config(true)), run(shape_config()));
            let covariance = shaped.uncertainty.covariance().unwrap();
            for (c, fan) in fans.iter().enumerate() {
                let plane = &shaped.laser_planes_cam[c];
                let shape = plane.bend().unwrap().shape().unwrap();
                for (k, value) in shape.coefficients_rad().iter().enumerate() {
                    let label = format!("cam{c}.plane.shape{}", k + 3);
                    z.push(value / covariance.std_dev(&label).unwrap());
                }
                let mut light = Vec::new();
                for v in train.end..VIEWS {
                    for (i, p) in laser_line(fan, c, v, surface).0.iter().enumerate() {
                        let key = (seed << 40) + (v * 1000 + i) as u64;
                        light.push(p + fan.axis * (SIGMA * 6e-5 * gauss(key)));
                    }
                }
                let truth = rms(light.iter().map(|p| {
                    let q = p.coords - nalgebra::Vector3::from(fan.apex);
                    fan.axis.dot(&q) - fan.coning.sin() * q.norm()
                }));
                let held_out = distance_rms(plane, &light);
                assert!(
                    held_out > 0.98 * truth,
                    "{surface:?} cam{c}: {held_out} below the noise's {truth}"
                );
                let points = sheet_points(fan, c, surface);
                off.push(distance_rms(plane, &points));
                bend_off.push(distance_rms(&bent.laser_planes_cam[c], &points));
            }
        }
        let largest = z.iter().fold(0.0_f64, |m, z| m.max(z.abs()));
        let [off, bend_off, z] = [off, bend_off, z].map(|v| rms(v.into_iter()));
        eprintln!(
            "{surface:?}: shape {:.1} µm off, bend {:.1}; coefficients over σ {z:.2} rms, \
             {largest:.1} at most",
            off * 1e6,
            bend_off * 1e6
        );
        assert!(largest < 4.0 && z < 1.3, "{surface:?}: {z}, {largest}");
        assert!(off < 1.8 * bend_off, "{surface:?}: {off} vs {bend_off}");
    }
}

/// A sheet with waves the four orders cannot follow: the shape still takes
/// away what it can, at noise of the size of real lines.
#[test]
fn a_sheet_of_higher_orders_is_improved() {
    let mut orders = SHAPE.to_vec();
    orders.extend([0.2e-3, 0.15e-3]);
    let fans = shaped(0.008, &orders);
    let surface = Surface::Pattern;
    let bent = calibrate(&fans, surface, 0.1, 4, rig_config(true));
    let shaped = calibrate(&fans, surface, 0.1, 4, shape_config());
    for (c, fan) in fans.iter().enumerate() {
        let points = sheet_points(fan, c, surface);
        let [bend, shape] = [&bent, &shaped].map(|e| distance_rms(&e.laser_planes_cam[c], &points));
        eprintln!(
            "cam{c}: bend {:.1} µm, shape {:.1} µm",
            bend * 1e6,
            shape * 1e6
        );
        assert!(shape < 0.45 * bend, "camera {c}: {shape} vs {bend}");
    }
}

/// A reader that knows only the plane and the bend measures about as well
/// with those of a shape's fit as with a fit of the bend alone.
#[test]
fn the_bend_beside_a_shape_is_about_the_bend_only_fit() {
    for surface in SURFACES {
        let fans = shaped(0.01, &SHAPE);
        let bent = calibrate(&fans, surface, 0.05, 5, rig_config(true));
        let shaped = calibrate(&fans, surface, 0.05, 5, shape_config());
        for (c, fan) in fans.iter().enumerate() {
            let points = sheet_points(fan, c, surface);
            let plane = shaped.laser_planes_cam[c].clone();
            let bend = plane.bend().unwrap().without_shape();
            let stripped = plane.clone().with_bend(bend).unwrap();
            let best = distance_rms(&bent.laser_planes_cam[c], &points);
            let beside = distance_rms(&stripped, &points);
            eprintln!(
                "{surface:?} cam{c}: the bend's fit {:.1} µm off, the shape's bend {:.1}",
                best * 1e6,
                beside * 1e6
            );
            assert!(beside < 1.1 * best, "{beside} vs {best}");
        }
    }
}

/// Fitted to the middle of a sheet and used on all of it, the shape is held
/// at its ends: beyond the lines it is off by about what the bend is. The
/// polynomials left to run would carry the noise off by several times that.
#[test]
fn beyond_the_lines_the_shape_is_held() {
    const MIDDLE: f64 = 0.6;
    for (truth, sigma) in [(&SHAPE[..], 0.1), (&[], 0.3)] {
        let fans = shaped(0.01, truth);
        let (mut bend_off, mut held_off, mut free_off) = (Vec::new(), Vec::new(), Vec::new());
        for seed in 1..=5 {
            let mut data = rig_dataset(&fans, Surface::Target, 0..VIEWS, sigma, seed);
            for view in &mut data.views {
                for pixels in view.laser_pixels.iter_mut().flatten() {
                    let cut = ((1.0 - MIDDLE) * 0.5 * SAMPLES as f64) as usize;
                    *pixels = pixels[cut..SAMPLES - cut].to_vec();
                }
            }
            let run = |config| {
                let views = upstream(Surface::Target, 0..VIEWS);
                calibrate_rig(data.clone(), views, config).unwrap()
            };
            let (bent, shaped) = (run(rig_config(true)), run(shape_config()));
            for (c, fan) in fans.iter().enumerate() {
                let plane = &shaped.laser_planes_cam[c];
                let shape = plane.bend().unwrap().shape().unwrap();
                assert!(shape.half_angle_rad() < 0.65 * HALF);
                // The sheet from the end of the lines to the end of the fan.
                let pose = cam_se3_rig()[c] * rig_se3_target()[4];
                let beyond: Vec<Pt3> = (0..SAMPLES)
                    .map(|i| HALF * (MIDDLE + 0.05 + 0.35 * i as f64 / SAMPLES as f64))
                    .flat_map(|phi| [phi, -phi])
                    .map(|phi| fan.lit(&cameras()[c], &pose, Surface::Target, phi).0)
                    .collect();
                bend_off.push(distance_rms(&bent.laser_planes_cam[c], &beyond));
                held_off.push(distance_rms(plane, &beyond));
                // The same coefficients, left to run beyond the fan.
                free_off.push(rms(beyond.iter().map(|p| {
                    let q = p.coords - nalgebra::Vector3::from(fan.apex);
                    let m = nalgebra::Vector3::from(shape.middle());
                    let across = plane.normal().cross(&m).dot(&q);
                    let t = across.atan2(m.dot(&q)) / shape.half_angle_rad();
                    let c = shape.coefficients_rad();
                    let sum = |t: f64| {
                        let t2 = t * t;
                        c[0] * (5.0 * t2 - 3.0) * t / 2.0
                            + c[1] * ((35.0 * t2 - 30.0) * t2 + 3.0) / 8.0
                            + c[2] * ((63.0 * t2 - 70.0) * t2 + 15.0) * t / 8.0
                            + c[3] * (((231.0 * t2 - 315.0) * t2 + 105.0) * t2 - 5.0) / 16.0
                    };
                    plane.point_distance(p) - q.norm() * (sum(t) - sum(t.signum()))
                })));
            }
        }
        let [bend, held, free] = [bend_off, held_off, free_off].map(|v| rms(v.into_iter()));
        eprintln!(
            "σ {sigma} px, beyond the lines: bend {:.0} µm, shape {:.0} µm, unheld {:.0} µm",
            bend * 1e6,
            held * 1e6,
            free * 1e6
        );
        assert!(held < 1.5 * bend, "σ {sigma}: {held} vs {bend}");
        // A sheet that is a polynomial flatters the polynomials; judge them
        // on the noise.
        if truth.is_empty() {
            assert!(free > 3.0 * held, "σ {sigma}: {free} vs {held}");
        }
    }
}

/// What the option needs and where it does not apply is an error, before any
/// solve where the config decides it.
#[test]
fn a_shape_is_refused_where_it_cannot_be_estimated() {
    let mut config = shape_config();
    config.optimize.estimate_bend = false;
    let mut session = CalibrationSession::<
        vision_calibration::rig_laserline_device::RigLaserlineDeviceProblem,
    >::new();
    let err = session.set_config(config).unwrap_err().to_string();
    assert!(
        err.contains("estimate_shape") && err.contains("estimate_bend"),
        "{err}"
    );

    let mut config = shape_device_config();
    config.optimize.estimate_bend = false;
    let mut session = CalibrationSession::<LaserlineDeviceProblem>::new();
    let err = session.set_config(config).unwrap_err().to_string();
    assert!(
        err.contains("estimate_shape") && err.contains("estimate_bend"),
        "{err}"
    );

    let mut config = RigHandeyeLaserlineConfig::default();
    config.laserline.optimize.estimate_shape = true;
    let mut session = CalibrationSession::<RigHandeyeLaserlineProblem>::new();
    let err = session.set_config(config).unwrap_err().to_string();
    assert!(err.contains("laserline.optimize.estimate_shape"), "{err}");

    // Two lines say too little of a sheet's shape, three are enough; the
    // error names the camera.
    let fans = shaped(0.01, &SHAPE);
    let run = |edit: &dyn Fn(&mut RigLaserlineDataset)| {
        let mut data = rig_dataset(&fans, Surface::Target, 0..VIEWS, 0.1, 1);
        edit(&mut data);
        calibrate_rig(data, upstream(Surface::Target, 0..VIEWS), shape_config())
    };
    let lines = |n: usize| {
        move |data: &mut RigLaserlineDataset| {
            for view in &mut data.views[n..] {
                view.laser_pixels[1] = None;
            }
        }
    };
    let err = run(&lines(2)).unwrap_err();
    assert!(
        err.contains("camera 1:") && err.contains("crossed by 2 of them,"),
        "{err}"
    );
    run(&lines(3)).unwrap();

    // No line but two crosses the middle: a gap in the fan.
    let gap = |data: &mut RigLaserlineDataset| {
        for view in &mut data.views[2..] {
            let pixels = view.laser_pixels[0].as_mut().unwrap();
            pixels.drain(14..27);
        }
    };
    let err = run(&gap).unwrap_err();
    assert!(
        err.contains("camera 0:") && err.contains("crossed by 2 of them"),
        "{err}"
    );
}

/// One line that reaches further than the others does not widen the fan the
/// shape is given over.
#[test]
fn one_long_line_does_not_set_the_fan() {
    let fans = shaped(0.01, &SHAPE);
    let mut data = rig_dataset(&fans, Surface::Target, 0..VIEWS, 0.1, 3);
    for view in &mut data.views[1..] {
        for pixels in view.laser_pixels.iter_mut().flatten() {
            *pixels = pixels[10..31].to_vec();
        }
    }
    let export = calibrate_rig(data, upstream(Surface::Target, 0..VIEWS), shape_config()).unwrap();
    for plane in &export.laser_planes_cam {
        let half = plane.bend().unwrap().shape().unwrap().half_angle_rad();
        assert!((half - 0.5 * HALF).abs() < 0.01, "{half}");
    }
}

/// The option and the shape are absent from the JSON when not used, and a
/// shaped calibration survives it.
#[test]
fn the_wire_format_has_a_shape_only_when_there_is_one() {
    let config = serde_json::to_value(rig_config(true)).unwrap();
    assert!(config["optimize"].get("estimate_shape").is_none());
    let config = serde_json::to_value(shape_config()).unwrap();
    assert_eq!(config["optimize"]["estimate_shape"], true);
    let back: RigLaserlineDeviceConfig = serde_json::from_value(config).unwrap();
    assert!(back.optimize.estimate_shape);

    let fans = shaped(0.01, &SHAPE);
    let run = |config| {
        let export = calibrate(&fans, Surface::Target, 0.1, 1, config);
        serde_json::to_value(export).unwrap()
    };
    let bent = run(rig_config(true));
    assert!(bent["laser_planes_cam"][0]["bend"].get("shape").is_none());
    let shaped = run(shape_config());
    let shape = &shaped["laser_planes_cam"][1]["bend"]["shape"];
    assert_eq!(shape["coefficients_rad"].as_array().unwrap().len(), 4);
    let back: RigLaserlineDeviceExport = serde_json::from_value(shaped.clone()).unwrap();
    assert_eq!(serde_json::to_value(back).unwrap(), shaped);
    // A plane read from the wire measures on the same sheet.
    let plane: LaserPlane = serde_json::from_value(shaped["laser_planes_cam"][0].clone()).unwrap();
    let points = sheet_points(&fans[0], 0, Surface::Target);
    assert!(distance_rms(&plane, &points) < 1e-5);
}

/// A held plane keeps the shape of its sheet, and a bend's fit drops a
/// seeded one.
#[test]
fn a_seeds_shape_is_held_with_its_plane() {
    use vision_calibration::laserline_device::{DeviceManualInit, step_init_with_seed};
    let fan = shaped(0.01, &SHAPE).swap_remove(0);
    let dataset = device_dataset(&fan, Surface::Target, 0.0, 0);
    let truth = calibrate_device(dataset.clone(), shape_device_config()).laser_plane;
    let run = |config| {
        let mut session = CalibrationSession::<LaserlineDeviceProblem>::new();
        session.set_config(config).unwrap();
        session.set_input(dataset.clone()).unwrap();
        let mut seed = DeviceManualInit::default();
        seed.laser_plane = Some(truth.clone());
        step_init_with_seed(&mut session, seed, None).unwrap();
        vision_calibration::laserline_device::step_optimize(&mut session, None).unwrap();
        session.export().unwrap()
    };
    let mut hold = device_config(false);
    hold.optimize.fix_plane = true;
    let held = run(hold);
    let coefficients = |p: &LaserPlane| p.bend().unwrap().shape().map(|s| s.coefficients_rad());
    assert_eq!(coefficients(&held.laser_plane), coefficients(&truth));
    let covariance = held.uncertainty.covariance().unwrap();
    assert!(
        covariance.fixed.iter().any(|l| l == "plane.shape3"),
        "{:?}",
        covariance.fixed
    );
    assert!(coefficients(&run(device_config(true)).laser_plane).is_none());
}

/// The stated σ of the shape and of measured points match their scatter over
/// 300 calibrations of the rig with independent pixel noise, whose upstream
/// calibration is itself off by its stated σ.
#[test]
#[ignore = "Monte-Carlo gate; run in release with --ignored"]
fn the_shapes_sigma_matches_monte_carlo() {
    const TRIALS: u64 = 300;
    const SIGMA: f64 = 0.3;
    for (surface, coning) in [(Surface::Target, 0.01), (Surface::Pattern, -0.005)] {
        let fans = shaped(coning, &SHAPE);
        let uncertain = UncertainUpstream::new();
        // Along the line, both ends included.
        let places = [-1.0, -0.6, 0.0, 0.5, 0.97];
        let mut orders = vec![(Vec::new(), Vec::new()); CAMERAS * 4];
        let mut depth = vec![(Vec::new(), Vec::new()); CAMERAS * places.len()];
        for trial in 0..TRIALS {
            let mut config = shape_config();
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
                let shape = plane.bend().unwrap().shape().unwrap();
                for (k, value) in shape.coefficients_rad().iter().enumerate() {
                    let label = format!("cam{c}.plane.shape{}", k + 3);
                    let slot = &mut orders[4 * c + k];
                    // Stated to the side of the fan's axis: a plane of the
                    // opposite sign turns the even orders over.
                    let side = plane.normal().dot(&fan.axis).signum();
                    slot.0.push(if k % 2 == 1 { side * value } else { *value });
                    slot.1.push(covariance.std_dev(&label).unwrap().powi(2));
                }
                let noise = PointCovariance::isotropic(1e-9).unwrap();
                for (i, place) in places.iter().enumerate() {
                    let pose = cam_se3_rig()[c] * rig_se3_target()[4];
                    let (_, px): (Pt3, Pt2) =
                        fan.lit(&cameras()[c], &pose, Surface::Target, HALF * place);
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
        let (k, z) = (ratios(&orders), ratios(&depth));
        eprintln!(
            "{surface:?}, {TRIALS} calibrations: scatter over stated σ of the shape's orders \
             {k:.3?}, of the depth along the line {z:.3?}; σ of order 3 {:.3} mrad",
            1e3 * (orders[0].1.iter().sum::<f64>() / TRIALS as f64).sqrt(),
        );
        // 300 trials resolve a ratio to 4 %: three of that.
        for ratio in k.iter().chain(&z) {
            assert!((0.88..1.12).contains(ratio), "{surface:?}: {ratio}");
        }
    }
}

/// Real lines are off by a smooth curve of their own in each view, as a shape
/// is. The covariance, scaled as a whole by what the views scatter, then
/// states the coefficients' σ to about a third; the pixels' noise alone
/// would state less than half.
#[test]
#[ignore = "Monte-Carlo gate; run in release with --ignored"]
fn the_shapes_sigma_covers_errors_along_a_line() {
    const TRIALS: u64 = 300;
    let fans = shaped(0.01, &SHAPE);
    let surface = Surface::Target;
    let mut orders = vec![(Vec::new(), Vec::new()); CAMERAS * 4];
    let mut white = orders.clone();
    let mut without = 0;
    for trial in 0..TRIALS {
        let mut data = rig_dataset(&fans, surface, 0..VIEWS, 0.05, trial + 1);
        for (v, view) in data.views.iter_mut().enumerate() {
            for (c, pixels) in view.laser_pixels.iter_mut().enumerate() {
                let key = (1 << 60) + 1000 * (trial * VIEWS as u64 + v as u64) + 100 * c as u64;
                for (i, px) in pixels.iter_mut().flatten().enumerate() {
                    let t = i as f64 / 20.0 - 1.0;
                    // Three waves of up to three periods over the line.
                    px.y += (1..=3)
                        .map(|n| {
                            let (a, b) = (gauss(key + 2 * n), gauss(key + 2 * n + 1));
                            let (sin, cos) = (std::f64::consts::PI * n as f64 * t).sin_cos();
                            0.05 * (a * cos + b * sin)
                        })
                        .sum::<f64>();
                }
            }
        }
        let export = calibrate_rig(data, upstream(surface, 0..VIEWS), shape_config()).unwrap();
        let covariance = export.uncertainty.covariance().unwrap();
        without += usize::from(covariance.view_scatter.is_none());
        for (c, fan) in fans.iter().enumerate() {
            let plane = &export.laser_planes_cam[c];
            let side = plane.normal().dot(&fan.axis).signum();
            let shape = plane.bend().unwrap().shape().unwrap();
            for (k, value) in shape.coefficients_rad().iter().enumerate() {
                let label = format!("cam{c}.plane.shape{}", k + 3);
                let variance = covariance.std_dev(&label).unwrap().powi(2);
                let value = if k % 2 == 1 { side * value } else { *value };
                let slot = &mut orders[4 * c + k];
                slot.0.push(value);
                slot.1.push(variance);
                let slot = &mut white[4 * c + k];
                slot.0.push(value);
                slot.1
                    .push(variance / covariance.view_scatter.unwrap_or(1.0));
            }
        }
    }
    let [stated, white] = [orders, white].map(|slots| {
        slots
            .iter()
            .map(|(v, s)| scatter_over_stated(v, s))
            .collect::<Vec<f64>>()
    });
    eprintln!(
        "scatter over stated σ {stated:.2?}, over that of the pixels' noise {white:.2?}; {without} of \
         {TRIALS} without a view scatter"
    );
    for (stated, white) in stated.iter().zip(&white) {
        assert!((0.8..1.45).contains(stated), "{stated}");
        assert!(*white > 1.5, "{white}");
    }
}
