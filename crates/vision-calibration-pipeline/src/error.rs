//! Typed error hierarchy for `vision-calibration-pipeline`.

use vision_calibration_core::Error as CoreError;
use vision_calibration_core::UncertaintyUnavailable;
use vision_calibration_linear::Error as LinearError;
use vision_calibration_optim::Error as OptimError;

/// Errors returned by `vision-calibration-pipeline` public APIs.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// An argument violates a documented precondition.
    #[error("invalid input: {reason}")]
    InvalidInput {
        /// Human-readable description of why the input was rejected.
        reason: String,
    },

    /// Not enough observations to proceed.
    #[error("insufficient data: need {need}, got {got}")]
    InsufficientData {
        /// Minimum number of observations required.
        need: usize,
        /// Actual number of observations supplied.
        got: usize,
    },

    /// Some blur points state a variance of their width and others do not
    /// (their covariance gives the width none). A fit weights every point
    /// by its stated precision or none.
    #[error(
        "blur points must all state a variance of their width or none: {with} do, {without} do not"
    )]
    MixedBlurCovariance {
        /// Blur points whose covariance gives their width a variance.
        with: usize,
        /// Blur points whose covariance does not.
        without: usize,
    },

    /// A blur shift is modelled but some features of a camera carry no
    /// blur: the shift of a feature without a measured blur is unknown.
    #[error(
        "camera {camera}: a blur shift needs the blur of every feature, and {without} of {total} \
         features have none"
    )]
    #[non_exhaustive]
    MissingBlur {
        /// The camera, by index in the input (0 for a single camera).
        camera: usize,
        /// Its features without a blur.
        without: usize,
        /// Its features.
        total: usize,
    },

    /// A camera's feature blur widths vary too little to estimate its blur
    /// shift: at one common blur width the shift is a principal-point
    /// shift.
    #[error(
        "camera {camera}: the feature blur widths vary by {relative_spread:.4} of their mean, \
         below {min}; a blur shift is then a principal-point shift and cannot be estimated"
    )]
    #[non_exhaustive]
    BlurShiftUnobservable {
        /// The camera, by index in the input (0 for a single camera).
        camera: usize,
        /// The blur widths' standard deviation over their mean.
        relative_spread: f64,
        /// The least relative spread an estimate accepts.
        min: f64,
    },

    /// A required resource (input, state, output) was not yet set in the session.
    #[error("session resource not available: {resource}")]
    NotAvailable {
        /// Name of the session resource that was expected but not yet populated.
        resource: &'static str,
    },

    /// The result has no parameter covariance, which the analysis needs.
    #[error("the result has no parameter covariance: {reason:?}")]
    CovarianceUnavailable {
        /// Why the result has none.
        reason: UncertaintyUnavailable,
    },

    /// A numerical failure (singular matrix, divergence, etc.).
    #[error("numerical failure: {0}")]
    Numerical(String),

    /// An export was written in a format version this library does not read.
    #[error("unsupported export schema_version {got} (this library reads {expected})")]
    UnsupportedExportVersion {
        /// The `schema_version` the export carries.
        got: u64,
        /// The version this library reads for that export type.
        expected: u32,
    },

    /// A JSON serialization or deserialization step failed; the message
    /// is the parser's own description, with the position when it has one.
    #[error("serialization error: {0}")]
    Serde(String),

    /// Error propagated from the core crate.
    #[error(transparent)]
    Core(#[from] CoreError),

    /// Error propagated from the linear crate.
    #[error(transparent)]
    Linear(#[from] LinearError),

    /// Error propagated from the optim crate.
    #[error(transparent)]
    Optim(OptimError),

    /// The run control's token was cancelled: the step, or the run, stopped
    /// and returned no result.
    #[error("cancelled")]
    Cancelled,
}

/// An optim error, with a cancelled solve lifted to [`Error::Cancelled`]:
/// one variant answers "was this run cancelled?" whichever crate stopped it.
impl From<OptimError> for Error {
    fn from(err: OptimError) -> Self {
        match err {
            OptimError::Cancelled => Self::Cancelled,
            other => Self::Optim(other),
        }
    }
}

impl From<vision_calibration_core::Cancelled> for Error {
    fn from(_: vision_calibration_core::Cancelled) -> Self {
        Self::Cancelled
    }
}

impl Error {
    /// A JSON failure as [`Error::Serde`], keeping its rendered message.
    pub(crate) fn serde(err: serde_json::Error) -> Self {
        Self::Serde(err.to_string())
    }

    /// An optim error raised by checking the caller's input: its invalid
    /// input is the pipeline's own [`Error::InvalidInput`]; others propagate
    /// as [`Error::Optim`].
    pub(crate) fn from_optim_input(err: OptimError) -> Self {
        match err {
            OptimError::InvalidInput { reason } => Self::InvalidInput { reason },
            err => err.into(),
        }
    }

    /// Construct an [`Error::InvalidInput`] with the given reason.
    pub(crate) fn invalid_input(reason: impl Into<String>) -> Self {
        Self::InvalidInput {
            reason: reason.into(),
        }
    }

    /// Construct an [`Error::Numerical`] with the given message.
    pub(crate) fn numerical(msg: impl Into<String>) -> Self {
        Self::Numerical(msg.into())
    }

    /// A linear initializer's failure, as [`Error::Numerical`] prefixed by
    /// `context` — except views that do not determine the intrinsics
    /// ([`LinearError::DegenerateViews`]), which stay typed as
    /// [`Error::Linear`] so that a caller can tell a capture to redo from a
    /// solver failure.
    pub(crate) fn linear_init(context: impl std::fmt::Display, err: LinearError) -> Self {
        match err {
            err @ LinearError::DegenerateViews { .. } => Self::Linear(err),
            other => Self::numerical(format!("{context}: {other}")),
        }
    }

    /// An optim failure, as [`Error::Numerical`] prefixed by `context` —
    /// except a cancelled solve, which stays [`Error::Cancelled`].
    pub(crate) fn optim(context: impl std::fmt::Display, err: OptimError) -> Self {
        match err {
            OptimError::Cancelled => Self::Cancelled,
            other => Self::numerical(format!("{context}: {other}")),
        }
    }

    /// Construct an [`Error::NotAvailable`] for a named resource.
    pub(crate) fn not_available(resource: &'static str) -> Self {
        Self::NotAvailable { resource }
    }
}
