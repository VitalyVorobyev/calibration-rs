//! The linear initializers without fixed radial coefficients
//! (`fixed_k1 = fixed_k2 = None`, the default) return what they returned
//! before the coefficients could be fixed.
//!
//! The expected values were produced by the implementation that predated
//! `fixed_k1` / `fixed_k2`, and the current one reproduces them bit for bit
//! on the machine that captured them. The tolerance (1e-9 relative) only
//! absorbs the last-bit differences of the platforms' `sin`/`cos` and
//! matrix-product kernels; a change to the fit's algebra moves these values
//! by many orders of magnitude more.

use nalgebra::{Translation3, UnitQuaternion};
use vision_calibration_core::synthetic::planar::{grid_points, project_views_all};
use vision_calibration_core::{
    BrownConrady5, Camera, DistortionModel, FxFyCxCy, Iso3, Mat3, Pinhole, PlanarDataset, Pt2,
    Real, ScheimpflugParams, Vec3, View, make_pinhole_camera,
};
use vision_calibration_linear::distortion_fit::{
    DistortionFitOptions, DistortionView, MetaHomography, estimate_distortion_from_homographies,
};
use vision_calibration_linear::iterative_intrinsics::{
    IterativeIntrinsicsOptions, estimate_intrinsics_iterative,
};
use vision_calibration_linear::scheimpflug_init::{
    ScheimpflugIntrinsicsInitOptions, estimate_scheimpflug_intrinsics_iterative,
};

const INTRINSICS: FxFyCxCy<Real> = FxFyCxCy {
    fx: 800.0,
    fy: 790.0,
    cx: 640.0,
    cy: 360.0,
};

fn poses() -> Vec<Iso3> {
    [
        (0.10, 0.00, 0.05, -0.12, -0.10, 0.60),
        (-0.15, 0.20, -0.10, -0.15, -0.05, 0.65),
        (0.25, -0.10, 0.00, -0.10, -0.12, 0.55),
        (0.00, 0.25, 0.10, -0.08, -0.08, 0.62),
        (-0.20, -0.15, -0.05, -0.14, -0.09, 0.58),
        (0.15, 0.15, 0.20, -0.11, -0.11, 0.70),
    ]
    .iter()
    .map(|&(rx, ry, rz, tx, ty, tz)| {
        Iso3::from_parts(
            Translation3::new(tx, ty, tz),
            UnitQuaternion::from_euler_angles(rx, ry, rz),
        )
    })
    .collect()
}

fn distortion() -> BrownConrady5<Real> {
    BrownConrady5 {
        k1: -0.2,
        k2: 0.05,
        k3: 0.0,
        p1: 0.001,
        p2: -0.001,
        iters: 8,
    }
}

fn pinhole_dataset() -> PlanarDataset {
    let camera = make_pinhole_camera(INTRINSICS, distortion());
    let views = project_views_all(&camera, &grid_points(9, 7, 0.03), &poses()).unwrap();
    PlanarDataset::new(views.into_iter().map(View::without_meta).collect()).unwrap()
}

/// Views whose homography is the ideal `K [r1 r2 t]`, with distorted pixels.
fn distortion_views() -> Vec<DistortionView> {
    let k = INTRINSICS.k_matrix();
    let dist = distortion();
    let board = grid_points(9, 7, 0.03);
    poses()
        .iter()
        .map(|pose| {
            let pixels: Vec<Pt2> = board
                .iter()
                .map(|p| {
                    let pc = pose.transform_point(p);
                    let n = dist.distort(&Pt2::new(pc.x / pc.z, pc.y / pc.z));
                    let h = k * Vec3::new(n.x, n.y, 1.0);
                    Pt2::new(h.x / h.z, h.y / h.z)
                })
                .collect();
            let r = pose.rotation.to_rotation_matrix();
            let mut homography = Mat3::zeros();
            homography.set_column(0, &(k * r.matrix().column(0)));
            homography.set_column(1, &(k * r.matrix().column(1)));
            homography.set_column(2, &(k * pose.translation.vector));
            DistortionView::new(
                vision_calibration_core::CorrespondenceView::new(board.clone(), pixels).unwrap(),
                MetaHomography { homography },
            )
        })
        .collect()
}

fn assert_close(name: &str, got: &[Real], want: &[Real]) {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-9 * w.abs().max(1.0),
            "{name}[{i}]: got {g:e}, want {w:e}"
        );
    }
}

#[test]
fn distortion_fit_without_fixed_coefficients_is_unchanged() {
    let mut opts = DistortionFitOptions::default();
    opts.fix_k3 = false;
    let d =
        estimate_distortion_from_homographies(&INTRINSICS.k_matrix(), &distortion_views(), opts)
            .unwrap();
    assert_close(
        "distortion",
        &[d.k1, d.k2, d.k3, d.p1, d.p2],
        &[
            -0.1999919896146254,
            0.04973520527418389,
            0.0019558687927803287,
            0.0009999948518578476,
            -0.0010000077940958728,
        ],
    );
}

#[test]
fn iterative_intrinsics_without_fixed_coefficients_is_unchanged() {
    let c =
        estimate_intrinsics_iterative(&pinhole_dataset(), IterativeIntrinsicsOptions::default())
            .unwrap();
    assert_close(
        "camera",
        &[
            c.k.fx, c.k.fy, c.k.cx, c.k.cy, c.dist.k1, c.dist.k2, c.dist.k3, c.dist.p1, c.dist.p2,
        ],
        &[
            823.4346173642261,
            813.2687498169903,
            641.3142589951726,
            356.28145337526627,
            0.07943942144297426,
            -2.185629727778423,
            0.0,
            0.0010011707417648722,
            0.0005286907355344068,
        ],
    );
}

#[test]
fn scheimpflug_init_without_fixed_coefficients_is_unchanged() {
    let sensor = ScheimpflugParams {
        tilt_x: 0.05,
        tilt_y: -0.01,
    };
    let distortion = BrownConrady5 {
        k1: -0.1,
        k2: 0.02,
        ..BrownConrady5::default()
    };
    let camera = Camera::new(Pinhole, distortion, sensor.compile(), INTRINSICS);
    let views = project_views_all(&camera, &grid_points(9, 7, 0.03), &poses()).unwrap();
    let dataset = PlanarDataset::new(views.into_iter().map(View::without_meta).collect()).unwrap();
    let s = estimate_scheimpflug_intrinsics_iterative(
        &dataset,
        ScheimpflugIntrinsicsInitOptions::default(),
    )
    .unwrap();
    let c = &s.camera;
    assert_close(
        "scheimpflug",
        &[
            c.k.fx,
            c.k.fy,
            c.k.cx,
            c.k.cy,
            c.dist.k1,
            c.dist.k2,
            c.dist.k3,
            c.dist.p1,
            c.dist.p2,
            s.sensor.tilt_x,
            s.sensor.tilt_y,
            s.mean_reproj_error,
        ],
        &[
            815.4506033374942,
            805.2170142767762,
            641.2400121053207,
            379.2876215792204,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.07251078048633813,
            -0.013725529670221458,
            0.30672012846109387,
        ],
    );
}
