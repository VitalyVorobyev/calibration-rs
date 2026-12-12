//! The lens model a distortion-aware detection works through.

/// A map between an image's pixels and an undistorted working frame, in
/// which the target is seen through a pinhole camera: a board plane maps to
/// the working frame by a homography.
///
/// A workspace internal of the distortion-aware dataset run
/// (`detector.ringgrid.distortion_aware`), outside the semver promise.
///
/// What the ring-grid detector does with it
/// ([`DetectorConfig::detect_with_mapper`]):
///
/// - **Ellipse centres** are fitted in the working frame, where a ring's
///   edges are conics again, and mapped back to image pixels.
/// - **Photometric centres** are still fitted in image pixels. Without a
///   mapper the fit models a marker through the board homography and a
///   per-marker affine correction. With one it uses the best projective
///   map to the mapped neighbourhood of the marker, which follows the
///   distortion across the marker better but still cannot bend with it: on
///   a strongly distorting lens part of the pull towards the principal
///   point remains.
///
/// The two maps must be inverses of each other wherever both are defined.
/// A point the lens model cannot map (outside its valid domain) gives
/// `None`. A calibrated camera's working frame is its pinhole: the
/// undistorted normalized coordinates of a pixel, through the camera's own
/// focal lengths and principal point, so the frame has about the image's
/// scale.
///
/// [`DetectorConfig::detect_with_mapper`]: crate::DetectorConfig::detect_with_mapper
pub trait PixelMapper: Send + Sync {
    /// The working-frame point of image pixel `image_xy`, or `None` outside
    /// the model's domain.
    fn image_to_working(&self, image_xy: [f64; 2]) -> Option<[f64; 2]>;

    /// The image pixel of working-frame point `working_xy`, or `None`
    /// outside the model's domain.
    fn working_to_image(&self, working_xy: [f64; 2]) -> Option<[f64; 2]>;
}
