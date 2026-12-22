//! OpenCV's `cv::FileStorage` YAML with the keys of its calibration
//! tutorial, one file per camera.

use nalgebra::{Matrix3, Vector3};
use vision_calibration_core::{DistortionKind, Iso3, ProjectionKind, SensorKind};

use super::model::{self, FISHEYE, OPENCV};
use super::yaml::{self, Keys};
use super::{
    Camera, InterchangeError, InterchangeFile, InterchangeFormat, InterchangeImportOptions,
    ReadCamera, TranslationUnit, contradiction, file_stem, iso_from_file,
};

const FORMAT: InterchangeFormat = InterchangeFormat::OpencvYaml;

/// `<id>.yml` of `camera`; `reference` is the first camera's id.
pub(super) fn write(
    camera: &Camera<'_>,
    reference: &str,
) -> Result<InterchangeFile, InterchangeError> {
    let model = camera.params.spec();
    let fisheye = match camera.params.projection.kind() {
        ProjectionKind::Pinhole => false,
        ProjectionKind::Equidistant => true,
        other => return Err(camera.unknown_projection(FORMAT, other)),
    };
    let layout: &[model::Term] = if fisheye {
        &FISHEYE
    } else {
        // The shortest list OpenCV has for the model.
        match model.map(|m| (m.distortion, m.sensor)) {
            Some((_, SensorKind::Scheimpflug)) => &OPENCV,
            Some((DistortionKind::Rational8, _)) => &OPENCV[..8],
            Some((DistortionKind::ThinPrism9, _)) => &OPENCV[..12],
            _ => &OPENCV[..5],
        }
    };
    let coefficients = model::coefficients(camera, FORMAT, layout)?;
    let k = camera.params.intrinsics;
    let [width, height] = camera.image_size;
    // The header is the file's first line: `FileStorage` refuses a file
    // that starts with anything else, a comment included.
    let mut text = format!(
        "%YAML:1.0\n---\n# Camera {id}. {note}\n\
         image_width: {width}\n\
         image_height: {height}\n\
         fisheye_model: {fisheye}\n",
        id = camera.id,
        note = super::UNCERTAINTY_NOTE,
        fisheye = u8::from(fisheye),
    );
    text += &matrix(
        "camera_matrix",
        3,
        3,
        &[k.fx, 0.0, k.cx, 0.0, k.fy, k.cy, 0.0, 0.0, 1.0],
    );
    text += &matrix(
        "distortion_coefficients",
        coefficients.len(),
        1,
        &coefficients,
    );
    if let Some(cam_se3_ref) = &camera.cam_se3_first {
        let r = cam_se3_ref.rotation.to_rotation_matrix().into_inner();
        let t = cam_se3_ref.translation.vector;
        text += &format!(
            "# x_{id} = R x_{reference} + T, as stereoCalibrate returns them\n\
             reference_camera: \"{reference}\"\n",
            id = camera.id
        );
        // nalgebra stores by columns, the file by rows.
        text += &matrix("R", 3, 3, r.transpose().as_slice());
        text += &matrix("T", 3, 1, t.as_slice());
        text += "translation_unit: \"m\"\n";
    }
    Ok(InterchangeFile::new(format!("{}.yml", camera.id), text))
}

/// One `!!opencv-matrix` entry, `values` by rows.
fn matrix(key: &str, rows: usize, cols: usize, values: &[f64]) -> String {
    format!(
        "{key}: !!opencv-matrix\n   rows: {rows}\n   cols: {cols}\n   dt: d\n   data: {}\n",
        yaml::list(values)
    )
}

/// The camera of `file`, the `index`-th of `count`; `first` names the first
/// camera, as its file does and as the options do.
pub(super) fn read(
    file: &InterchangeFile,
    index: usize,
    count: usize,
    first: &[&str],
    options: &InterchangeImportOptions,
) -> Result<ReadCamera, InterchangeError> {
    let name = &file.file_name;
    // `%YAML:1.0` is OpenCV's own first line and no YAML directive. The
    // line stays, empty, so the lines of errors are the file's.
    let text = file.text.strip_prefix('\u{feff}').unwrap_or(&file.text);
    let body = if text.starts_with("%YAML") {
        text.find('\n').map_or("", |end| &text[end..])
    } else {
        text
    };
    let mut keys = yaml::parse(name, body)?;

    let image_size = if keys.has("image_width") || keys.has("image_height") {
        Some([keys.count("image_width")?, keys.count("image_height")?])
    } else {
        None
    };
    let k = keys.matrix_of::<3, 3>("camera_matrix")?;
    if k == [[0.0; 3]; 3] {
        return Err(InterchangeError::Uncalibrated { file: name.clone() });
    }
    let intrinsics = model::intrinsics_of(&k).map_err(|e| keys.invalid("camera_matrix", e))?;
    let values = keys.vector("distortion_coefficients")?;

    let stated = if keys.has("fisheye_model") {
        Some(match keys.count("fisheye_model")? {
            0 => ProjectionKind::Pinhole,
            1 => ProjectionKind::Equidistant,
            other => {
                return Err(keys.invalid("fisheye_model", format!("is {other}, not 0 or 1")));
            }
        })
    } else if values.len() != 4 {
        // Only a pinhole camera has another number of coefficients.
        Some(ProjectionKind::Pinhole)
    } else {
        None
    };
    super::check_projection(name, stated, options)?;
    let projection = stated
        .or(options.projection)
        .ok_or_else(|| InterchangeError::AmbiguousProjection { file: name.clone() })?;
    let params = match projection {
        ProjectionKind::Equidistant => model::fisheye(intrinsics, &values),
        _ => model::opencv_pinhole(intrinsics, &values),
    }
    .map_err(|e| keys.invalid("distortion_coefficients", e))?;

    // The pose of one camera alone has no camera to refer to: it stays
    // unread, and so in `omitted`.
    let cam_se3_first = if count > 1 && (keys.has("R") || keys.has("T")) {
        if index == 0 {
            return Err(keys.invalid(
                "R",
                "gives the first file's camera a pose; the first file is the reference camera's",
            ));
        }
        Some(read_pose(&mut keys, name, first, options)?)
    } else {
        None
    };
    Ok(ReadCamera {
        file: name.clone(),
        id: file_stem(name),
        image_size,
        params,
        cam_se3_first,
        unread: keys.unread(),
    })
}

/// The pose in the first camera's frame, `x = R·x_first + T`, in metres.
fn read_pose(
    keys: &mut Keys<'_>,
    file: &str,
    first: &[&str],
    options: &InterchangeImportOptions,
) -> Result<Iso3, InterchangeError> {
    if keys.has("reference_camera") {
        let reference = keys.text("reference_camera")?;
        if !first.contains(&reference.as_str()) {
            return Err(keys.invalid(
                "reference_camera",
                format!(
                    "is `{reference}`, not the first camera `{}`",
                    first.join("` or `")
                ),
            ));
        }
    }
    let r = keys.matrix_of::<3, 3>("R")?;
    let t = keys.vector("T")?;
    let [x, y, z] = t[..] else {
        return Err(keys.invalid("T", format!("holds {} values, not 3", t.len())));
    };
    let stated = if keys.has("translation_unit") {
        let text = keys.text("translation_unit")?;
        Some(TranslationUnit::from_symbol(&text).ok_or_else(|| {
            keys.invalid("translation_unit", format!("is {text:?}, not m, cm or mm"))
        })?)
    } else {
        None
    };
    if let (Some(stated), Some(given)) = (stated, options.translation_unit)
        && stated != given
    {
        return Err(contradiction(
            file,
            "translation unit",
            stated.symbol(),
            given.symbol(),
        ));
    }
    let unit = stated.or(options.translation_unit).ok_or_else(|| {
        InterchangeError::TranslationUnitMissing {
            file: file.to_string(),
        }
    })?;
    let r = Matrix3::from_fn(|row, col| r[row][col]);
    iso_from_file(&r, unit.in_metres(Vector3::new(x, y, z))).map_err(|e| keys.invalid("R", e))
}
