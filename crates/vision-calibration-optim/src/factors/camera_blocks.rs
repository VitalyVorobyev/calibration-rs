//! The camera blocks at the head of a factor's parameter list, evaluated
//! through the core camera models.
//!
//! A factor's camera is data (a [`CameraModelSpec`]); its parameter blocks
//! are `[intrinsics, projection?, distortion?, sensor?]`, the optional blocks
//! present exactly when their kind has parameters. Evaluation dispatches per
//! slot through the kind's methods in `vision_calibration_core`, so this
//! module holds no camera math and a new model needs no change here.

use nalgebra::{DVector, Point2, RealField, Vector3};
use vision_calibration_core::{CameraModelSpec, Ray, SensorMap};

/// A factor's camera: its spec and its parameter blocks.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CameraBlocks<'a, T: RealField> {
    spec: CameraModelSpec,
    intrinsics: &'a [T],
    projection: &'a [T],
    distortion: &'a [T],
    sensor: &'a [T],
}

impl<'a, T: RealField> CameraBlocks<'a, T> {
    /// A camera from its blocks; a slot without parameters takes `&[]`.
    #[inline]
    pub(crate) fn new(
        spec: CameraModelSpec,
        intrinsics: &'a [T],
        projection: &'a [T],
        distortion: &'a [T],
        sensor: &'a [T],
    ) -> Self {
        debug_assert!(intrinsics.len() >= 4, "intrinsics must have 4 params");
        debug_assert_eq!(projection.len(), spec.projection.dim());
        debug_assert_eq!(distortion.len(), spec.distortion.dim());
        debug_assert_eq!(sensor.len(), spec.sensor.dim());
        Self {
            spec,
            intrinsics,
            projection,
            distortion,
            sensor,
        }
    }

    /// Split an IR-ordered block list into the camera implied by `spec` and
    /// the remaining (chain) blocks.
    #[inline]
    pub(crate) fn split(
        spec: CameraModelSpec,
        params: &'a [DVector<T>],
    ) -> (Self, &'a [DVector<T>]) {
        let mut rest = &params[1..];
        let mut take = |dim: usize| -> &'a [T] {
            if dim == 0 {
                return &[];
            }
            let (head, tail) = rest.split_first().expect("camera block missing");
            rest = tail;
            head.as_slice()
        };
        let projection = take(spec.projection.dim());
        let distortion = take(spec.distortion.dim());
        let sensor = take(spec.sensor.dim());
        let camera = Self::new(spec, params[0].as_slice(), projection, distortion, sensor);
        (camera, rest)
    }

    /// Split a flat parameter vector `[intrinsics, projection, distortion,
    /// sensor, rest…]` into the camera implied by `spec` and the rest.
    #[inline]
    pub(crate) fn from_flat(spec: CameraModelSpec, flat: &'a [T]) -> (Self, &'a [T]) {
        let (intrinsics, rest) = flat.split_at(4);
        let (projection, rest) = rest.split_at(spec.projection.dim());
        let (distortion, rest) = rest.split_at(spec.distortion.dim());
        let (sensor, rest) = rest.split_at(spec.sensor.dim());
        let camera = Self::new(spec, intrinsics, projection, distortion, sensor);
        (camera, rest)
    }

    /// The camera's parameter blocks in IR order, those without parameters
    /// left out: the inverse of [`Self::split`].
    #[inline]
    pub(crate) fn blocks(&self) -> impl Iterator<Item = &'a [T]> {
        [
            self.intrinsics,
            self.projection,
            self.distortion,
            self.sensor,
        ]
        .into_iter()
        .filter(|block| !block.is_empty())
    }

    /// The intrinsics block `[fx, fy, cx, cy]`.
    #[inline]
    pub(crate) fn intrinsics(&self) -> &'a [T] {
        self.intrinsics
    }

    /// The camera with what every projection needs of its sensor computed.
    #[inline]
    pub(crate) fn prepare(&self) -> PreparedCamera<'a, T> {
        PreparedCamera {
            sensor: self.spec.sensor.map(self.sensor),
            blocks: Self { ..*self },
        }
    }

    /// Pixel of a camera-frame point.
    #[inline]
    pub(crate) fn project(&self, p_c: &Vector3<T>) -> (T, T) {
        self.prepare().project(p_c)
    }

    /// Undistorted normalized coordinates of a pixel.
    #[inline]
    pub(crate) fn pixel_to_normalized(&self, pixel: [f64; 2]) -> Point2<T> {
        let k = self.intrinsics;
        let u = T::from_f64(pixel[0]).unwrap();
        let v = T::from_f64(pixel[1]).unwrap();
        let s = Point2::new(
            (u - k[2].clone()) / k[0].clone(),
            (v - k[3].clone()) / k[1].clone(),
        );
        let d = self.spec.sensor.to_normalized(self.sensor, &s);
        self.spec.distortion.undistort(self.distortion, &d)
    }

    /// The camera ray through a pixel.
    #[inline]
    pub(crate) fn pixel_ray(&self, pixel: [f64; 2]) -> Ray<T> {
        let n = self.pixel_to_normalized(pixel);
        self.spec.projection.unproject(self.projection, &n)
    }
}

/// A camera about to project many points: its blocks and the sensor's map.
#[derive(Debug, Clone)]
pub(crate) struct PreparedCamera<'a, T: RealField> {
    blocks: CameraBlocks<'a, T>,
    sensor: SensorMap<T>,
}

impl<T: RealField> PreparedCamera<'_, T> {
    /// Pixel of a camera-frame point.
    #[inline]
    pub(crate) fn project(&self, p_c: &Vector3<T>) -> (T, T) {
        let CameraBlocks {
            spec,
            intrinsics: k,
            projection,
            distortion,
            ..
        } = &self.blocks;
        let n = spec.projection.project(projection, p_c);
        let d = spec.distortion.distort(distortion, &n);
        let [x, y]: [T; 2] = self.sensor.to_sensor(&d).coords.into();
        (
            k[0].clone() * x + k[2].clone(),
            k[1].clone() * y + k[3].clone(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::DVector;
    use num_dual::Dual64;
    use vision_calibration_core::{DistortionKind, SensorKind};

    /// At zero distortion the undistortion's real part converges before the
    /// first step, but its derivative with respect to the coefficients must
    /// still be the exact one: `∂x_u/∂k1 = −x·r²` (first order in `k`).
    #[test]
    fn undistort_derivative_at_zero_distortion() {
        let (x, y) = (0.3_f64, -0.2_f64);
        let r2 = x * x + y * y;
        let intr = [1.0, 1.0, 0.0, 0.0].map(Dual64::from);
        let mut d = DVector::from_element(5, Dual64::from(0.0));
        d[0] = Dual64::new(0.0, 1.0);
        let spec = CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Identity);
        let camera = CameraBlocks::new(spec, &intr, &[], d.as_slice(), &[]);
        let n = camera.pixel_to_normalized([x, y]);
        assert!((n.x.re - x).abs() < 1e-15 && (n.y.re - y).abs() < 1e-15);
        assert!((n.x.eps + x * r2).abs() < 1e-12, "∂x_u/∂k1 = {}", n.x.eps);
        assert!((n.y.eps + y * r2).abs() < 1e-12, "∂y_u/∂k1 = {}", n.y.eps);
    }

    #[test]
    fn equidistant_and_division_dual_derivatives_stay_finite_at_singularities() {
        use nalgebra::{Point2, Vector3};
        use vision_calibration_core::{DistortionModel, Division, Equidistant, ProjectionModel};

        // Equidistant::project at +z axis (x=0, y=0, z>0) and at z = 0 (90 deg).
        for (px, pz) in [(0.0, 1.0), (1.0, 0.0)] {
            let p_x = Vector3::new(Dual64::new(px, 1.0), Dual64::from(0.0), Dual64::from(pz));
            let p_z = Vector3::new(Dual64::from(px), Dual64::from(0.0), Dual64::new(pz, 1.0));
            let qx = Equidistant.project(&p_x);
            let qz = Equidistant.project(&p_z);
            assert!(qx.x.re.is_finite() && qx.x.eps.is_finite());
            assert!(qz.x.re.is_finite() && qz.x.eps.is_finite());
            if pz == 0.0 {
                assert!((qz.x.eps + 1.0).abs() < 1e-12, "∂n_x/∂z = {}", qz.x.eps);
            }
        }
        // Equidistant::unproject at optical center (0, 0).
        let n0 = Point2::new(Dual64::new(0.0, 1.0), Dual64::from(0.0));
        let ray = Equidistant.unproject(&n0);
        assert!(
            ray.direction
                .iter()
                .all(|v| v.re.is_finite() && v.eps.is_finite())
        );
        assert!((ray.direction.x.eps - 1.0).abs() < 1e-12);

        // Division::distort clamped past invertible disc <= 0.
        let div = Division {
            lambda: Dual64::new(1.0, 1.0),
        };
        let d = div.distort(&Point2::new(Dual64::new(1.0, 1.0), Dual64::from(0.0)));
        assert!(d.x.re.is_finite() && d.x.eps.is_finite());
        assert!(d.y.re.is_finite() && d.y.eps.is_finite());
    }
}
