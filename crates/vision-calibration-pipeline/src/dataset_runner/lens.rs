//! A calibrated camera's lens model as the detector's pixel mapper: the
//! distortion-aware ring-grid pass (`detector.ringgrid.distortion_aware`).
//!
//! The working frame is the camera's pinhole: a pixel's undistorted
//! normalized coordinates through the camera's own `fx, fy, cx, cy`. The
//! sensor tilt is undone with the distortion, so a board plane maps to the
//! working frame by a homography for every camera model.

use nalgebra::{Point2, Vector3};
use serde_json::Value;

use vision_calibration_core::{CameraModel, CameraParams, FxFyCxCy, IntrinsicsModel, Real};
use vision_calibration_detect::PixelMapper;

/// Largest round-trip error, image pixels, at which a pixel's working-frame
/// point is trusted: the lens model's inverse is iterative and may not
/// converge outside its valid domain.
const ROUND_TRIP_PX: Real = 1e-3;

/// A calibrated camera as a [`PixelMapper`], with the parameters it was
/// built from as its detection-cache identity.
#[derive(Debug, Clone)]
pub(crate) struct CameraLens {
    model: CameraModel,
    k: FxFyCxCy<Real>,
    /// The camera's parameters as JSON, folded into the cache key of each
    /// detection through it.
    params: Value,
}

impl PartialEq for CameraLens {
    fn eq(&self, other: &Self) -> bool {
        self.params == other.params
    }
}

impl CameraLens {
    /// The lens of the camera `params` describe.
    ///
    /// # Errors
    ///
    /// As [`CameraParams::build`]: a singular sensor homography.
    pub(crate) fn new(params: &CameraParams) -> Result<Self, vision_calibration_core::Error> {
        let model = params.build()?;
        let params_json = serde_json::to_value(params)
            .expect("camera parameters are a plain record of numbers; they serialize");
        Ok(Self {
            model,
            k: params.intrinsics,
            params: params_json,
        })
    }

    /// The cache identity of a detection through this lens.
    pub(crate) fn cache_identity(&self) -> &Value {
        &self.params
    }

    fn project_normalized(&self, x: Real, y: Real) -> Option<Point2<Real>> {
        let px = self.model.project_point_c(&Vector3::new(x, y, 1.0))?;
        (px.x.is_finite() && px.y.is_finite()).then_some(px)
    }
}

impl PixelMapper for CameraLens {
    fn image_to_working(&self, [u, v]: [f64; 2]) -> Option<[f64; 2]> {
        let ray = self.model.backproject_pixel(&Point2::new(u, v));
        let p = ray.point_at_unit_depth()?;
        if !(p.x.is_finite() && p.y.is_finite()) {
            return None;
        }
        // The inverse is iterative: keep only a point that projects back
        // onto the pixel.
        let back = self.project_normalized(p.x, p.y)?;
        if (back.x - u).hypot(back.y - v) > ROUND_TRIP_PX {
            return None;
        }
        let w = self.k.sensor_to_pixel(&Point2::new(p.x, p.y));
        Some([w.x, w.y])
    }

    fn working_to_image(&self, [x, y]: [f64; 2]) -> Option<[f64; 2]> {
        let n = self.k.pixel_to_sensor(&Point2::new(x, y));
        let px = self.project_normalized(n.x, n.y)?;
        Some([px.x, px.y])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vision_calibration_core::{
        BrownConrady5, DistortionParams, ProjectionParams, SensorParams,
    };

    fn camera(k1: Real) -> CameraParams {
        CameraParams::new(
            ProjectionParams::Pinhole,
            DistortionParams::BrownConrady5 {
                params: BrownConrady5 {
                    k1,
                    k2: 0.1,
                    k3: 0.0,
                    p1: 1e-4,
                    p2: -2e-4,
                    iters: 8,
                },
            },
            SensorParams::Identity,
            FxFyCxCy {
                fx: 800.0,
                fy: 790.0,
                cx: 330.0,
                cy: 235.0,
            },
        )
    }

    /// The two maps are inverses, the working frame is the pinhole (a
    /// pixel's undistorted normalized point through `K`), and the principal
    /// point is fixed.
    #[test]
    fn maps_are_inverse_and_the_working_frame_is_the_pinhole() {
        let params = camera(-0.38);
        let lens = CameraLens::new(&params).unwrap();
        let model = params.build().unwrap();
        for &(u, v) in &[(330.0, 235.0), (10.0, 12.0), (630.0, 470.0), (100.0, 400.0)] {
            let w = lens.image_to_working([u, v]).unwrap();
            let back = lens.working_to_image(w).unwrap();
            assert!(
                (back[0] - u).hypot(back[1] - v) < 1e-6,
                "{u},{v} -> {back:?}"
            );
            let ray = model.backproject_pixel(&Point2::new(u, v));
            let p = ray.point_at_unit_depth().unwrap();
            assert!((w[0] - (800.0 * p.x + 330.0)).abs() < 1e-9);
            assert!((w[1] - (790.0 * p.y + 235.0)).abs() < 1e-9);
        }
        let c = lens.image_to_working([330.0, 235.0]).unwrap();
        assert!((c[0] - 330.0).abs() < 1e-9 && (c[1] - 235.0).abs() < 1e-9);
    }

    /// Two lenses compare by their parameters.
    #[test]
    fn identity_is_the_parameters() {
        let a = CameraLens::new(&camera(-0.38)).unwrap();
        assert_eq!(a, CameraLens::new(&camera(-0.38)).unwrap());
        assert_ne!(a, CameraLens::new(&camera(-0.30)).unwrap());
    }
}
