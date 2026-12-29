//! Exact scenes traced forward ([`test_rig`]), analytic curved surfaces, and
//! the error bar against the scatter of noisy lines.

use nalgebra::{Rotation3, Vector3};
use vision_calibration_core::{LaserPlane, TargetCover};

use super::test_rig::{CAMERAS, Rig, glass, move_sheet};
use super::*;
use crate::rig_laserline_device::RigLaserlineDeviceExport;

/// The pairs of a ring of six whose lines are not parallel.
fn ring_pairs() -> Vec<[usize; 2]> {
    (0..CAMERAS)
        .flat_map(|a| (a + 1..CAMERAS).map(move |b| [a, b]))
        .filter(|[a, b]| b - a != 3)
        .collect()
}

fn snap(export: &RigLaserlineDeviceExport, view: usize) -> LaserSnap {
    laser_snap(export, view, &CrossingOptions::default()).unwrap()
}

/// The height the line of `camera` reads where it is nearest to `at`.
fn height_at(snap: &LaserSnap, camera: usize, at: &Pt3) -> f64 {
    let line = &snap.lines[camera];
    let nearest = line
        .points
        .iter()
        .zip(&line.height_m)
        .min_by(|a, b| (a.0 - at).norm().total_cmp(&(b.0 - at).norm()));
    *nearest.unwrap().1
}

fn covers() -> Vec<Option<(TargetCover, LaserScatter)>> {
    vec![
        None,
        Some((glass(), LaserScatter::CoverTop)),
        Some((glass(), LaserScatter::Pattern)),
    ]
}

/// With the true calibration every laser reads height zero and the lines
/// meet: with and without a cover, with planes and bent sheets, the target
/// facing either way.
#[test]
fn exact_lines_meet_at_all_twelve_crossings() {
    for cover in covers() {
        for bend_rad in [0.0, 0.004] {
            let export = Rig {
                cover,
                bend_rad,
                ..Rig::default()
            }
            .export();
            for view in 0..export.rig_se3_target.len() {
                let snap = snap(&export, view);
                assert_eq!(snap.view, view);
                assert_eq!(snap.lines.len(), CAMERAS);
                for line in &snap.lines {
                    assert_eq!(line.points.len(), 500);
                    assert_eq!(line.pixels.len(), 500);
                    assert_eq!(line.mirror_angle_deg.as_ref().unwrap().len(), 500);
                    let highest = line.height_m.iter().fold(0.0_f64, |m, h| m.max(h.abs()));
                    assert!(highest < 1e-9, "{cover:?} {bend_rad}: {highest}");
                }
                let pairs: Vec<_> = snap.crossings.iter().map(|c| c.cameras).collect();
                assert_eq!(pairs, ring_pairs());
                for c in &snap.crossings {
                    // A bent sheet's line is an arc; the straight fits of
                    // two alike arcs keep a fraction of a micrometre.
                    let limit = if bend_rad == 0.0 { 1e-9 } else { 1e-7 };
                    assert!(c.distance_m.abs() < limit, "{cover:?} {bend_rad}: {c:?}");
                    assert!((45.0..=75.0).contains(&c.angle_deg), "{c:?}");
                    // The surface's normal, toward the rig's origin.
                    let target_z = export.rig_se3_target[view].rotation * Vector3::z();
                    let normal = Vector3::from(c.normal);
                    assert!(normal.dot(&target_z).abs() > 1.0 - 1e-9);
                    assert!(normal.dot(&c.point.coords) < 0.0);
                    assert!(c.mirror_angle_deg.unwrap() > 20.0);
                }
            }
        }
    }
}

/// A sheet moved by a known amount: the distance is the height that moves
/// the target back onto the sheet, `−δ · r_z / (n · r)` for the ray `r` of
/// the crossing, with the sign of the first camera minus the second.
#[test]
fn a_moved_sheet_shows_as_the_height_it_misreads() {
    const MOVED: usize = 2;
    let delta = 30e-6;
    let mut export = Rig::default().export();
    move_sheet(&mut export, MOVED, delta);
    for view in 0..export.rig_se3_target.len() {
        let snap = snap(&export, view);
        assert_eq!(snap.crossings.len(), 12);
        let mut seen = 0;
        for c in &snap.crossings {
            if !c.cameras.contains(&MOVED) {
                assert!(c.distance_m.abs() < 1e-9, "{c:?}");
                continue;
            }
            seen += 1;
            // In the camera's frame: the target's normal toward it, the
            // ray through the crossing and the sheet.
            let toward_camera = export.cam_se3_rig[MOVED].rotation * Vector3::from(c.normal);
            let ray = (export.cam_se3_rig[MOVED] * c.point).coords.normalize();
            let sheet: &LaserPlane = &export.laser_planes_cam[MOVED];
            // The ray has to go `t` further to meet the moved sheet.
            let t = delta / sheet.normal().dot(&ray);
            let height = t * ray.dot(&toward_camera);
            assert!(height.abs() > 30e-6, "the test has a visible height");
            let sign = if c.cameras[0] == MOVED { 1.0 } else { -1.0 };
            assert!(
                (c.distance_m - sign * height).abs() < 0.01 * height.abs(),
                "view {view}: {c:?}, predicted {height}"
            );
        }
        assert_eq!(seen, 4);
    }
}

/// Under a cover the crossing's distance is the difference of the two
/// heights, whichever of the two sheets is wrong.
#[test]
fn a_crossing_is_the_difference_of_the_two_heights() {
    let mut export = Rig {
        cover: Some((glass(), LaserScatter::Pattern)),
        bend_rad: 0.004,
        ..Rig::default()
    }
    .export();
    move_sheet(&mut export, 0, 40e-6);
    move_sheet(&mut export, 1, -25e-6);
    let snap = snap(&export, 1);
    for c in &snap.crossings {
        let [a, b] = c.cameras.map(|camera| height_at(&snap, camera, &c.point));
        assert!((c.distance_m - (a - b)).abs() < 1e-6, "{c:?}: {a} {b}");
    }
}

/// The apexes come from the export's field or a sheet's bend. Lines on the
/// pattern under a cover need them; elsewhere only the mirror angle does.
#[test]
fn apexes_are_needed_under_a_cover_only() {
    let covered = Rig {
        cover: Some((glass(), LaserScatter::Pattern)),
        views: 1,
        ..Rig::default()
    };
    let mut flat = covered.export();
    flat.laser_apexes_cam.clear();
    let err = laser_snap(&flat, 0, &CrossingOptions::default()).unwrap_err();
    assert!(err.to_string().contains("laser_apexes_cam"), "{err}");
    assert!(matches!(err, Error::InvalidInput { .. }));

    let stated = Rig {
        bend_rad: 0.004,
        ..covered
    }
    .export();
    let mut bent = stated.clone();
    bent.laser_apexes_cam.clear();
    let (from_field, from_bend) = (snap(&stated, 0), snap(&bent, 0));
    assert_eq!(from_bend.crossings.len(), 12);
    for (a, b) in from_field.crossings.iter().zip(&from_bend.crossings) {
        assert!((a.distance_m - b.distance_m).abs() < 1e-9);
        assert!((a.mirror_angle_deg.unwrap() - b.mirror_angle_deg.unwrap()).abs() < 1e-6);
    }

    let mut bare = Rig {
        views: 1,
        ..Rig::default()
    }
    .export();
    bare.laser_apexes_cam.clear();
    let snap = snap(&bare, 0);
    assert!(snap.lines.iter().all(|l| l.mirror_angle_deg.is_none()));
    assert_eq!(snap.crossings.len(), 12);
    assert!(snap.crossings.iter().all(|c| c.mirror_angle_deg.is_none()));
}

/// The fit refracts a laser's rays from the stated apex's foot on the plane,
/// so an apex stated off the plane changes no height.
#[test]
fn an_apex_stated_off_the_plane_reads_as_its_foot() {
    for bend_rad in [0.0, 0.004] {
        let exact = Rig {
            cover: Some((glass(), LaserScatter::Pattern)),
            bend_rad,
            ..Rig::default()
        }
        .export();
        let mut stated = exact.clone();
        for (apex, plane) in stated
            .laser_apexes_cam
            .iter_mut()
            .zip(&exact.laser_planes_cam)
        {
            *apex = (Pt3::from(*apex) + plane.normal().into_inner() * 0.001).into();
        }
        for view in 0..exact.rig_se3_target.len() {
            for line in &snap(&stated, view).lines {
                let worst = line.height_m.iter().fold(0.0, |m: f64, h| m.max(h.abs()));
                assert!(worst < 1e-9, "camera {}: {worst:e} m", line.camera);
            }
        }
    }
}

/// The mirror angle against the reflected ray built by hand: at 0 the
/// camera sits on it.
#[test]
fn the_mirror_angle_is_from_the_reflected_ray() {
    let point = Pt3::new(0.01, 0.02, 0.0);
    let apex = Pt3::new(-0.09, 0.02, 0.1);
    let camera = Pt3::new(0.21, 0.02, 0.2);
    assert!(mirror_angle_deg(&point, &camera, &apex) < 1e-5);
    let overhead = Pt3::new(0.01, 0.02, 0.3);
    assert!((mirror_angle_deg(&point, &overhead, &apex) - 45.0).abs() < 1e-9);
    // Seen from the other side of the target's frame.
    let flip = |p: Pt3| Pt3::new(p.x, p.y, -p.z);
    let turned = mirror_angle_deg(&point, &flip(overhead), &flip(apex));
    assert!((turned - 45.0).abs() < 1e-9);
}

#[test]
fn a_snap_needs_a_rig_laser_export_and_one_of_its_views() {
    let export = Rig {
        views: 1,
        ..Rig::default()
    }
    .export();
    let options = CrossingOptions::default();
    let err = laser_snap(&export, 1, &options).unwrap_err();
    assert!(err.to_string().contains("view 1 out of range"), "{err}");
    for width in [0.0, -1.0, f64::NAN] {
        let options = CrossingOptions::new(width, LineShape::Straight);
        assert!(laser_snap(&export, 0, &options).is_err());
    }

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
    let err = laser_snap(&rig, 0, &options).unwrap_err();
    assert!(err.to_string().contains("rig_extrinsics"), "{err}");

    // An empty view is no error.
    let mut unlit = export.clone();
    unlit.diagnostics.per_feature_residuals.laser.clear();
    let snap = laser_snap(&unlit, 0, &options).unwrap();
    assert!(snap.lines.is_empty() && snap.crossings.is_empty());
}

#[test]
fn a_snap_and_the_options_round_trip_as_json() {
    let export = Rig {
        views: 1,
        ..Rig::default()
    }
    .export();
    let snap = snap(&export, 0);
    let json = serde_json::to_string(&snap).unwrap();
    assert_eq!(serde_json::from_str::<LaserSnap>(&json).unwrap(), snap);

    let curved = CrossingOptions::curved();
    let json = serde_json::to_value(curved).unwrap();
    assert_eq!(
        json,
        serde_json::json!({"half_width_m": 0.012, "shape": "curved"})
    );
    assert_eq!(
        serde_json::from_value::<CrossingOptions>(json).unwrap(),
        curved
    );
    let empty: CrossingOptions = serde_json::from_str("{}").unwrap();
    assert_eq!(empty, CrossingOptions::default());
}

// ─────────────────────────────────────────────────────────────────────────────
// Lines given as points
// ─────────────────────────────────────────────────────────────────────────────

/// Two lines on the surface `z = 0.2 + depth(x, y)`, whose directions over
/// the `xy` plane are `azimuths`, through its origin, from `from` to `to`
/// metres along them.
fn two_lines(
    azimuths: [f64; 2],
    [from, to]: [f64; 2],
    depth: impl Fn(f64, f64) -> f64,
) -> Vec<LaserLine> {
    const N: usize = 400;
    azimuths
        .iter()
        .enumerate()
        .map(|(camera, azimuth)| {
            let points = (0..N)
                .map(|i| {
                    let s = from + (to - from) * i as f64 / (N - 1) as f64;
                    let (x, y) = (s * azimuth.cos(), s * azimuth.sin());
                    Pt3::new(x, y, 0.2 + depth(x, y))
                })
                .collect();
            LaserLine::new(camera, points)
        })
        .collect()
}

const SIXTY: f64 = std::f64::consts::FRAC_PI_3;

/// On curved surfaces of 50 mm radius the parabolas meet, and the straight
/// lines do not: on a cylinder one line is more curved than the other, and
/// each straight fit lies below its arc by a share of the sagitta.
#[test]
fn parabolas_meet_on_a_curved_surface_and_straight_lines_do_not() {
    let distance = |options: &CrossingOptions, depth: &dyn Fn(f64, f64) -> f64| {
        let lines = two_lines([0.1, 0.1 + SIXTY], [-0.02, 0.02], depth);
        let crossings = laser_crossings(&lines, options).unwrap();
        assert_eq!(crossings.len(), 1);
        crossings[0].distance_m
    };
    let r = 0.05_f64;
    let sphere = move |x: f64, y: f64| r - (r * r - x * x - y * y).sqrt();
    let cylinder = move |x: f64, _: f64| r - (r * r - x * x).sqrt();
    let curved = CrossingOptions::curved();
    let straight = CrossingOptions::default();
    assert!(distance(&curved, &sphere).abs() < 1e-6);
    let left = distance(&curved, &cylinder).abs();
    assert!(left < 2e-6, "a circle is no parabola: {left}");
    let parabolic = move |x: f64, _: f64| x * x / (2.0 * r);
    assert!(distance(&curved, &parabolic).abs() < 1e-9);
    assert!(
        distance(&straight, &sphere).abs() < 1e-6,
        "alike arcs cancel"
    );
    let bias = distance(&straight, &cylinder).abs();
    assert!((150e-6..200e-6).contains(&bias), "{bias}");
}

/// No crossing is made up: not past a line's end, not between lines too
/// near parallel, too far apart, or with too few points.
#[test]
fn a_crossing_needs_both_lines_across_it() {
    let flat = |_: f64, _: f64| 0.0;
    let options = CrossingOptions::default();
    let count = |lines: &[LaserLine]| laser_crossings(lines, &options).unwrap().len();
    assert_eq!(count(&two_lines([0.0, SIXTY], [-0.02, 0.02], flat)), 1);

    // Both start before, at, and 5 mm after the crossing.
    assert_eq!(count(&two_lines([0.0, SIXTY], [-0.0058, 0.03], flat)), 1);
    assert_eq!(count(&two_lines([0.0, SIXTY], [-0.004, 0.03], flat)), 0);
    assert_eq!(count(&two_lines([0.0, SIXTY], [0.0, 0.03], flat)), 0);
    assert_eq!(count(&two_lines([0.0, SIXTY], [0.005, 0.03], flat)), 0);

    // 15° apart, 20° apart, and parallel 2 mm apart.
    let degrees = |angle: f64| [0.0, angle.to_radians()];
    assert_eq!(count(&two_lines(degrees(15.0), [-0.02, 0.02], flat)), 0);
    assert_eq!(count(&two_lines(degrees(20.0), [-0.02, 0.02], flat)), 1);
    let mut parallel = two_lines([0.0, 0.0], [-0.02, 0.02], flat);
    parallel[1].points.iter_mut().for_each(|p| p.y += 0.002);
    assert_eq!(count(&parallel), 0);

    // 9 mm apart along the normal.
    let mut apart = two_lines([0.0, SIXTY], [-0.02, 0.02], flat);
    apart[1].points.iter_mut().for_each(|p| p.z += 0.009);
    assert_eq!(count(&apart), 0);

    // 0.8 mm between points leaves 20 within 8 mm, 1 mm 16.
    let mut thin = two_lines([0.0, SIXTY], [-0.02, 0.02], flat);
    thin[0].points = thin[0].points.iter().step_by(10).copied().collect();
    assert_eq!(count(&thin), 0);
    assert_eq!(count(&[]), 0);
    assert_eq!(
        count(&[LaserLine::new(0, Vec::new()), LaserLine::new(1, Vec::new())]),
        0
    );
}

#[test]
fn bad_lines_are_refused_and_the_order_of_lines_does_not_matter() {
    let options = CrossingOptions::default();
    let mut lines = two_lines([0.0, SIXTY], [-0.02, 0.02], |_, _| 0.0);
    lines[1].points.iter_mut().for_each(|p| p.z += 1e-4);
    let forward = laser_crossings(&lines, &options).unwrap();
    // The second line is farther from the origin.
    assert!((forward[0].distance_m - 1e-4).abs() < 1e-12);
    assert!((forward[0].point.z - 0.20005).abs() < 1e-12);
    assert!((forward[0].angle_deg - 60.0).abs() < 1e-9);
    assert_eq!(forward[0].mirror_angle_deg, None);
    lines.reverse();
    assert_eq!(laser_crossings(&lines, &options).unwrap(), forward);

    lines[0].points[7].y = f64::NAN;
    let err = laser_crossings(&lines, &options).unwrap_err();
    assert!(err.to_string().contains("not finite"), "{err}");
    lines[0] = lines[1].clone();
    let err = laser_crossings(&lines, &options).unwrap_err();
    assert!(err.to_string().contains("two laser lines"), "{err}");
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

    /// `n` values of unit variance, each the mean of `run` white ones:
    /// correlated over `run` neighbours.
    fn correlated(&mut self, n: usize, run: usize) -> Vec<f64> {
        let white: Vec<f64> = (0..n + run).map(|_| self.gauss()).collect();
        let scale = (run as f64).sqrt();
        (0..n)
            .map(|i| white[i..i + run].iter().sum::<f64>() / scale)
            .collect()
    }
}

/// The scatter of the distance over noisy lines, and the stated σ
/// (root mean square over the trials).
fn scatter_and_sigma(run: usize, options: &CrossingOptions) -> (f64, f64) {
    const TRIALS: usize = 6000;
    let clean = two_lines([0.2, 0.2 + SIXTY], [-0.04, 0.04], |_, _| 0.0);
    let turn = Rotation3::from_euler_angles(0.3, -0.2, 0.0);
    let normal = turn * Vector3::z();
    let mut rng = Rng(17);
    let (mut distances, mut variances) = (0.0, 0.0);
    for _ in 0..TRIALS {
        let noisy: Vec<LaserLine> = clean
            .iter()
            .map(|line| {
                let noise = rng.correlated(line.points.len(), run);
                let points = line
                    .points
                    .iter()
                    .zip(noise)
                    .map(|(p, e)| turn * p + normal * (20e-6 * e))
                    .collect();
                LaserLine::new(line.camera, points)
            })
            .collect();
        let c = &laser_crossings(&noisy, options).unwrap()[0];
        distances += c.distance_m.powi(2);
        variances += c.sigma_m.powi(2);
    }
    let rms = |sum: f64| (sum / TRIALS as f64).sqrt();
    (rms(distances), rms(variances))
}

/// The stated σ against the scatter over noise, white and correlated over
/// 1.4 and 3 mm of the line (7 and 15 points of 0.2 mm).
#[test]
fn sigma_is_the_scatter_for_white_and_for_correlated_noise() {
    for run in [1, 7, 15] {
        for options in [CrossingOptions::default(), CrossingOptions::curved()] {
            let (scatter, sigma) = scatter_and_sigma(run, &options);
            let ratio = sigma / scatter;
            println!(
                "run {run} {:?}: scatter {scatter:.2e} ratio {ratio:.3}",
                options.shape
            );
            assert!((0.85..1.15).contains(&ratio), "{run} {options:?}: {ratio}");
        }
    }
}
