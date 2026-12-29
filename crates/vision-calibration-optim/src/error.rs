//! Typed error enum for `vision-calibration-optim`.

use vision_calibration_core::Error as CoreError;

/// Errors returned by public APIs in `vision-calibration-optim`.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Input data is invalid (e.g. mismatched lengths, wrong parameter count).
    #[error("invalid input: {reason}")]
    InvalidInput {
        /// Human-readable description of why the input was rejected.
        reason: String,
    },

    /// Not enough data to proceed.
    #[error("insufficient data: need {need}, got {got}")]
    InsufficientData {
        /// Minimum number of observations required.
        need: usize,
        /// Actual number of observations supplied.
        got: usize,
    },

    /// A matrix inversion or decomposition produced a degenerate result.
    #[error("singular matrix or degenerate configuration")]
    Singular,

    /// A numerical operation failed unexpectedly.
    #[error("numerical failure: {0}")]
    Numerical(String),

    /// The laser lines of a camera do not determine the bend of its laser's
    /// sheet ([`LaserBend`](vision_calibration_core::LaserBend)): their fan
    /// is too narrow, or the lines are too few or too noisy. Raised before
    /// the solve.
    #[error(
        "camera {camera}: the laser lines do not determine a bend of the laser's sheet: it is \
         uncertain by {sigma_rad:.3} rad, above {max_rad:.3}. A longer part of the line, or \
         more views, determine it; else fit planes, without the bend, for all cameras"
    )]
    #[non_exhaustive]
    BendUndetermined {
        /// The camera, by index in the input (0 for a single camera).
        camera: usize,
        /// The bend's standard deviation, radians, each line counted as one
        /// measurement as uncertain as its pixels scatter; infinite when the
        /// lines leave it free.
        sigma_rad: f64,
        /// The largest such standard deviation an estimate accepts.
        max_rad: f64,
    },

    /// The laser lines of a camera do not determine the shape of its laser's
    /// sheet ([`LaserShape`](vision_calibration_core::LaserShape)): too few
    /// of them cross a part of the fan, or they are too noisy. Raised before
    /// the solve.
    #[error(
        "camera {camera}: the laser lines do not determine a shape of the laser's sheet: {}. More \
         views whose lines span the whole fan determine it; else fit the bend alone, without the \
         shape, for all cameras",
        if lines < min_lines {
            format!("a part of its fan is crossed by {lines} of them, {min_lines} are needed")
        } else {
            format!("its coefficients are uncertain by {sigma_rad:.4} rad, {max_rad:.4} is accepted")
        }
    )]
    #[non_exhaustive]
    ShapeUndetermined {
        /// The camera, by index in the input (0 for a single camera).
        camera: usize,
        /// The number of lines that cross the least covered part of the fan.
        lines: usize,
        /// The number an estimate needs there.
        min_lines: usize,
        /// The largest standard deviation of a coefficient, radians, each
        /// line counted as one measurement as uncertain as its pixels
        /// scatter; infinite when the lines leave one free, or too few cross
        /// a part of the fan.
        sigma_rad: f64,
        /// The largest such standard deviation an estimate accepts.
        max_rad: f64,
    },

    /// The run control's token was cancelled; the solve returned no
    /// result.
    #[error("cancelled")]
    Cancelled,

    /// Forwarded error from `vision-calibration-core`.
    #[error(transparent)]
    Core(#[from] CoreError),
}

impl From<vision_calibration_core::Cancelled> for Error {
    fn from(_: vision_calibration_core::Cancelled) -> Self {
        Self::Cancelled
    }
}

impl Error {
    /// Convenience constructor for [`Error::InvalidInput`].
    pub(crate) fn invalid_input(reason: impl Into<String>) -> Self {
        Self::InvalidInput {
            reason: reason.into(),
        }
    }

    /// Convenience constructor for [`Error::Numerical`].
    pub(crate) fn numerical(msg: impl Into<String>) -> Self {
        Self::Numerical(msg.into())
    }
}
