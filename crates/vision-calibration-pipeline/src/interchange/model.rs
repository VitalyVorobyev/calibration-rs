//! Our camera models against the formats' coefficient lists. A term is
//! matched by what it multiplies, not by its name: `k4` is in the
//! denominator of the rational model and the `r⁸` term of Kannala-Brandt.

use vision_calibration_core::{
    CameraParams, DistortionKind, DistortionParams, FxFyCxCy, ProjectionParams, Real, SensorKind,
    SensorParams,
};

use super::{Camera, InterchangeError, InterchangeFormat};

/// What a coefficient multiplies, on the normalized coordinates (`r`) or,
/// for a fisheye camera, on the incidence angle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Term {
    R2,
    R4,
    R6,
    R8,
    P1,
    P2,
    /// Denominator terms of the rational model.
    D2,
    D4,
    D6,
    /// Thin-prism terms: `s1 r² + s2 r⁴` in x, `s3 r² + s4 r⁴` in y.
    S1,
    S2,
    S3,
    S4,
    /// The division model's λ, which no format has.
    Lambda,
    TiltX,
    TiltY,
}

/// OpenCV's `distCoeffs`, whole; the shorter lists are its first 4, 5, 8
/// and 12.
pub(super) const OPENCV: [Term; 14] = [
    Term::R2,
    Term::R4,
    Term::P1,
    Term::P2,
    Term::R6,
    Term::D2,
    Term::D4,
    Term::D6,
    Term::S1,
    Term::S2,
    Term::S3,
    Term::S4,
    Term::TiltX,
    Term::TiltY,
];

/// The four coefficients of the equidistant fisheye model, the same in all
/// three formats.
pub(super) const FISHEYE: [Term; 4] = [Term::R2, Term::R4, Term::R6, Term::R8];

/// The terms of a distortion model, in the order of its
/// `param_names`; `None` for a model this table does not know.
fn distortion_terms(kind: DistortionKind) -> Option<&'static [Term]> {
    use Term::*;
    match kind {
        DistortionKind::None => Some(&[]),
        DistortionKind::BrownConrady5 => Some(&[R2, R4, R6, P1, P2]),
        DistortionKind::Rational8 => Some(&[R2, R4, R6, D2, D4, D6, P1, P2]),
        DistortionKind::ThinPrism9 => Some(&[R2, R4, R6, P1, P2, S1, S2, S3, S4]),
        DistortionKind::Division1 => Some(&[Lambda]),
        DistortionKind::KannalaBrandt4 => Some(&[R2, R4, R6, R8]),
        _ => None,
    }
}

/// The coefficients of `camera` in the order of `layout`, zero where it has
/// none; an error for a coefficient, not zero, `layout` has no place for.
pub(super) fn coefficients(
    camera: &Camera<'_>,
    format: InterchangeFormat,
    layout: &[Term],
) -> Result<Vec<Real>, InterchangeError> {
    let no_model = |part: String| InterchangeError::NoModel {
        camera: camera.id.to_string(),
        format,
        part,
    };
    let params = camera.params;
    let Some(model) = params.spec() else {
        return Err(no_model("sensor homography".into()));
    };
    let distortion = distortion_terms(model.distortion)
        .ok_or_else(|| no_model(format!("{:?} distortion", model.distortion)))?;
    let sensor: &[Term] = match model.sensor {
        SensorKind::Identity => &[],
        SensorKind::Scheimpflug => &[Term::TiltX, Term::TiltY],
        other => return Err(no_model(format!("{other:?} sensor"))),
    };
    let names = model
        .distortion
        .param_names()
        .iter()
        .chain(model.sensor.param_names());
    let values = [params.distortion.values(), params.sensor.values()].concat();
    let mut written = vec![0.0; layout.len()];
    for ((term, name), value) in distortion.iter().chain(sensor).zip(names).zip(values) {
        match layout.iter().position(|slot| slot == term) {
            Some(slot) => written[slot] = value,
            None if value == 0.0 => {}
            None => {
                return Err(InterchangeError::NoSlot {
                    camera: camera.id.to_string(),
                    format,
                    model,
                    coefficient: (*name).to_string(),
                    value,
                });
            }
        }
    }
    Ok(written)
}

/// The distortion of model `kind` whose terms have the `values` of
/// `layout`, zero for a term `layout` does not have.
fn distortion(kind: DistortionKind, layout: &[Term], values: &[Real]) -> DistortionParams {
    let ordered: Vec<Real> = distortion_terms(kind)
        .unwrap_or_default()
        .iter()
        .map(|term| {
            layout
                .iter()
                .position(|slot| slot == term)
                .and_then(|slot| values.get(slot).copied())
                .unwrap_or(0.0)
        })
        .collect();
    DistortionParams::from_values(kind, &ordered)
        .expect("a model of the table has as many values as terms")
}

/// The pinhole camera of OpenCV's coefficients `values` (4, 5, 8, 12 or
/// 14). The length does not name the model (`calibrateCamera` returns 14
/// for the rational one), so the terms that are not zero do.
pub(super) fn opencv_pinhole(
    intrinsics: FxFyCxCy<Real>,
    values: &[Real],
) -> Result<CameraParams, String> {
    if !matches!(values.len(), 4 | 5 | 8 | 12 | 14) {
        return Err(format!(
            "holds {} values; a pinhole camera has 4, 5, 8, 12 or 14",
            values.len()
        ));
    }
    let used = |terms: &[Term]| {
        OPENCV
            .iter()
            .zip(values)
            .any(|(term, value)| terms.contains(term) && *value != 0.0)
    };
    let kind = match (
        used(&[Term::D2, Term::D4, Term::D6]),
        used(&[Term::S1, Term::S2, Term::S3, Term::S4]),
    ) {
        (true, true) => {
            return Err(
                "holds a denominator (k4 to k6) and thin-prism terms (s1 to s4) together, which \
                 no camera model here has"
                    .into(),
            );
        }
        (true, false) => DistortionKind::Rational8,
        (false, true) => DistortionKind::ThinPrism9,
        (false, false) => DistortionKind::BrownConrady5,
    };
    let sensor = if used(&[Term::TiltX, Term::TiltY]) {
        SensorParams::from_values(SensorKind::Scheimpflug, &values[12..14])
            .expect("a Scheimpflug sensor has two values")
    } else {
        SensorParams::Identity
    };
    Ok(CameraParams::new(
        ProjectionParams::Pinhole,
        distortion(kind, &OPENCV, values),
        sensor,
        intrinsics,
    ))
}

/// The fisheye camera of the coefficients `k1 k2 k3 k4`.
pub(super) fn fisheye(intrinsics: FxFyCxCy<Real>, values: &[Real]) -> Result<CameraParams, String> {
    if values.len() != FISHEYE.len() {
        return Err(format!(
            "holds {} values; a fisheye camera has 4",
            values.len()
        ));
    }
    Ok(CameraParams::new(
        ProjectionParams::Equidistant,
        distortion(DistortionKind::KannalaBrandt4, &FISHEYE, values),
        SensorParams::Identity,
        intrinsics,
    ))
}

/// The intrinsics of a camera matrix; an error for one with a skew, or that
/// is not a camera's.
pub(super) fn intrinsics_of(k: &[[f64; 3]; 3]) -> Result<FxFyCxCy<Real>, String> {
    if k[0][1] != 0.0 {
        return Err(format!(
            "has a skew of {}, which no camera model here has",
            k[0][1]
        ));
    }
    if [k[1][0], k[2][0], k[2][1]] != [0.0; 3] || k[2][2] != 1.0 {
        return Err("is not of the form [fx 0 cx; 0 fy cy; 0 0 1]".into());
    }
    intrinsics(k[0][0], k[1][1], k[0][2], k[1][2])
}

/// The intrinsics of positive focal lengths.
pub(super) fn intrinsics(fx: f64, fy: f64, cx: f64, cy: f64) -> Result<FxFyCxCy<Real>, String> {
    if fx <= 0.0 || fy <= 0.0 {
        return Err(format!(
            "has a focal length that is not positive ({fx}, {fy})"
        ));
    }
    Ok(FxFyCxCy { fx, fy, cx, cy })
}
