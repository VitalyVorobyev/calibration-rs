//! The lens model a distortion-aware detection works through.

/// A map between an image's pixels and an undistorted working frame, in
/// which the target is seen through a pinhole camera: a board plane maps to
/// the working frame by a homography.
///
/// A detector that takes one ([`DetectorConfig::detect_with_mapper`])
/// fits each marker in the working frame, where its rings are ellipses
/// again, and reports its centre back in image pixels. Without one, a
/// marker on a strongly distorting lens is modelled through a homography
/// and a per-marker affine map, which cannot bend with the distortion
/// across the marker.
///
/// The two maps must be inverses of each other wherever both are defined.
/// A pixel the lens model cannot map (outside its valid domain) gives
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
