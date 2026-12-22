//! Kalibr's camera chain, `camchain.yaml`: every camera in one file, each
//! posed in the frame of the one before it.

use nalgebra::{Matrix3, Vector3};
use vision_calibration_core::{
    CameraParams, DistortionParams, Iso3, ProjectionKind, ProjectionParams, SensorParams,
};

use super::model::{self, FISHEYE, OPENCV};
use super::yaml::{self, Keys};
use super::{
    Camera, InterchangeError, InterchangeFile, InterchangeFormat, InterchangeImportOptions,
    ReadCamera, TranslationUnit, contradiction, iso_from_file,
};

const FORMAT: InterchangeFormat = InterchangeFormat::KalibrCamchain;
const FILE: &str = "camchain.yaml";

/// `camchain.yaml` of `cameras`.
pub(super) fn write(cameras: &[Camera<'_>]) -> Result<InterchangeFile, InterchangeError> {
    let mut text = format!("# {}\n", super::UNCERTAINTY_NOTE);
    let mut previous: Option<Iso3> = None;
    for (index, camera) in cameras.iter().enumerate() {
        let (name, layout): (&str, &[model::Term]) = match camera.params.projection.kind() {
            // Kalibr's `radtan` is OpenCV's first four.
            ProjectionKind::Pinhole => ("radtan", &OPENCV[..4]),
            ProjectionKind::Equidistant => ("equidistant", &FISHEYE),
            other => return Err(camera.unknown_projection(FORMAT, other)),
        };
        let coefficients = model::coefficients(camera, FORMAT, layout)?;
        let k = camera.params.intrinsics;
        let [width, height] = camera.image_size;
        text += &format!(
            "cam{index}: # {id}\n\
             \x20 camera_model: pinhole\n\
             \x20 intrinsics: {intrinsics}\n\
             \x20 distortion_model: {name}\n\
             \x20 distortion_coeffs: {coefficients}\n\
             \x20 resolution: [{width}, {height}]\n",
            id = camera.id,
            intrinsics = yaml::list(&[k.fx, k.fy, k.cx, k.cy]),
            coefficients = yaml::list(&coefficients),
        );
        if let Some(cam_se3_first) = &camera.cam_se3_first {
            // C_n · C_(n−1)⁻¹; the first camera's C is the identity.
            let step = match &previous {
                Some(previous) => cam_se3_first * previous.inverse(),
                None => *cam_se3_first,
            };
            text += "  T_cn_cnm1:\n";
            for row in step.to_homogeneous().row_iter() {
                let row: Vec<f64> = row.iter().copied().collect();
                text += &format!("  - {}\n", yaml::list(&row));
            }
            previous = Some(*cam_se3_first);
        }
    }
    Ok(InterchangeFile::new(FILE, text))
}

/// The cameras of `file` in the order of their numbers, and the keys beside
/// them that were not read.
pub(super) fn read(
    file: &InterchangeFile,
    options: &InterchangeImportOptions,
) -> Result<(Vec<ReadCamera>, Vec<String>), InterchangeError> {
    let name = &file.file_name;
    let mut chain = yaml::parse(name, &file.text)?;
    // Kalibr counts its cameras from cam0 without a gap.
    let count = chain
        .names()
        .iter()
        .filter(|key| {
            key.strip_prefix("cam")
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        })
        .count()
        .max(1);
    if let Some(given) = options.translation_unit
        && given != TranslationUnit::Metre
        && count > 1
    {
        return Err(contradiction(name, "translation unit", "m", given.symbol()));
    }
    let mut cameras = Vec::with_capacity(count);
    let mut previous = Iso3::identity();
    for index in 0..count {
        let id = format!("cam{index}");
        let mut keys = chain.mapping(&id)?;
        let params = read_params(&mut keys, name, &id, options)?;
        let image_size = Some(keys.size("resolution")?);
        let cam_se3_first = if index == 0 {
            if keys.has("T_cn_cnm1") {
                return Err(keys.invalid("T_cn_cnm1", "gives the chain's first camera a pose"));
            }
            None
        } else {
            let step = read_step(&mut keys)?;
            previous = step * previous;
            Some(previous)
        };
        cameras.push(ReadCamera {
            file: name.clone(),
            id,
            image_size,
            params,
            cam_se3_first,
            unread: keys.unread(),
        });
    }
    Ok((cameras, chain.unread()))
}

fn read_params(
    keys: &mut Keys<'_>,
    file: &str,
    id: &str,
    options: &InterchangeImportOptions,
) -> Result<CameraParams, InterchangeError> {
    let unsupported = |key: &str, model: String, supported: &str| {
        Err(InterchangeError::UnsupportedModel {
            file: file.to_string(),
            key: format!("{id}.{key}"),
            model,
            supported: supported.to_string(),
        })
    };
    let camera_model = keys.text("camera_model")?;
    if camera_model != "pinhole" {
        return unsupported("camera_model", camera_model, "pinhole");
    }
    let values = keys.numbers("intrinsics")?;
    let [fx, fy, cx, cy] = values[..] else {
        return Err(keys.invalid(
            "intrinsics",
            format!("holds {} values; a pinhole camera has 4", values.len()),
        ));
    };
    let k = model::intrinsics(fx, fy, cx, cy).map_err(|e| keys.invalid("intrinsics", e))?;
    let distortion_model = keys.text("distortion_model")?;
    let projection = match distortion_model.as_str() {
        "radtan" | "none" => ProjectionKind::Pinhole,
        "equidistant" | "equi" => ProjectionKind::Equidistant,
        _ => {
            return unsupported(
                "distortion_model",
                distortion_model,
                "radtan, equidistant, none",
            );
        }
    };
    super::check_projection(&format!("{file}, {id}"), Some(projection), options)?;
    let expected = if distortion_model == "none" { 0 } else { 4 };
    let values = if expected == 0 && !keys.has("distortion_coeffs") {
        Vec::new()
    } else {
        keys.numbers("distortion_coeffs")?
    };
    if values.len() != expected {
        return Err(keys.invalid(
            "distortion_coeffs",
            format!(
                "holds {} values; {distortion_model} has {expected}",
                values.len()
            ),
        ));
    }
    if expected == 0 {
        return Ok(CameraParams::new(
            ProjectionParams::Pinhole,
            DistortionParams::None,
            SensorParams::Identity,
            k,
        ));
    }
    match projection {
        ProjectionKind::Equidistant => model::fisheye(k, &values),
        _ => model::opencv_pinhole(k, &values),
    }
    .map_err(|e| keys.invalid("distortion_coeffs", e))
}

/// `T_cn_cnm1`: the previous camera's coordinates to this one's, metres.
fn read_step(keys: &mut Keys<'_>) -> Result<Iso3, InterchangeError> {
    let m = keys.transform("T_cn_cnm1")?;
    if m[3] != [0.0, 0.0, 0.0, 1.0] {
        return Err(keys.invalid("T_cn_cnm1", "has a last row that is not 0, 0, 0, 1"));
    }
    let r = Matrix3::from_fn(|row, col| m[row][col]);
    iso_from_file(&r, Vector3::new(m[0][3], m[1][3], m[2][3]))
        .map_err(|e| keys.invalid("T_cn_cnm1", e))
}
