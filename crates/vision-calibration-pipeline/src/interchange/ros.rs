//! ROS `camera_info` YAML, as `camera_calibration_parsers` reads and writes
//! it, one file per camera.

use vision_calibration_core::{DistortionKind, ProjectionKind};

use super::model::{self, FISHEYE, OPENCV};
use super::yaml;
use super::{
    Camera, InterchangeError, InterchangeFile, InterchangeFormat, InterchangeImportOptions,
    ReadCamera, file_stem,
};

const FORMAT: InterchangeFormat = InterchangeFormat::RosCameraInfo;
const PLUMB_BOB: &str = "plumb_bob";
const RATIONAL: &str = "rational_polynomial";
const EQUIDISTANT: &str = "equidistant";
const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// `<id>.yaml` of `camera`, in the monocular form: `R` the identity, `P`
/// the camera matrix.
pub(super) fn write(camera: &Camera<'_>) -> Result<InterchangeFile, InterchangeError> {
    let (name, layout): (&str, &[model::Term]) = match camera.params.projection.kind() {
        ProjectionKind::Equidistant => (EQUIDISTANT, &FISHEYE),
        ProjectionKind::Pinhole => match camera.params.distortion.kind() {
            DistortionKind::Rational8 => (RATIONAL, &OPENCV[..8]),
            _ => (PLUMB_BOB, &OPENCV[..5]),
        },
        other => return Err(camera.unknown_projection(FORMAT, other)),
    };
    let coefficients = model::coefficients(camera, FORMAT, layout)?;
    let k = camera.params.intrinsics;
    let [width, height] = camera.image_size;
    let mut text = format!(
        "# {note}\n\
         image_width: {width}\n\
         image_height: {height}\n\
         camera_name: \"{id}\"\n",
        id = camera.id,
        note = super::UNCERTAINTY_NOTE,
    );
    text += &matrix(
        "camera_matrix",
        3,
        &[k.fx, 0.0, k.cx, 0.0, k.fy, k.cy, 0.0, 0.0, 1.0],
    );
    text += &format!("distortion_model: {name}\n");
    text += &matrix("distortion_coefficients", 1, &coefficients);
    text += &matrix("rectification_matrix", 3, IDENTITY.as_flattened());
    text += &matrix(
        "projection_matrix",
        3,
        &[
            k.fx, 0.0, k.cx, 0.0, 0.0, k.fy, k.cy, 0.0, 0.0, 0.0, 1.0, 0.0,
        ],
    );
    Ok(InterchangeFile::new(format!("{}.yaml", camera.id), text))
}

/// `values` by rows.
fn matrix(key: &str, rows: usize, values: &[f64]) -> String {
    format!(
        "{key}:\n  rows: {rows}\n  cols: {}\n  data: {}\n",
        values.len() / rows,
        yaml::list(values)
    )
}

/// The camera of `file`.
pub(super) fn read(
    file: &InterchangeFile,
    options: &InterchangeImportOptions,
) -> Result<ReadCamera, InterchangeError> {
    let name = &file.file_name;
    let mut keys = yaml::parse(name, &file.text)?;
    let image_size = Some([keys.count("image_width")?, keys.count("image_height")?]);
    let id = if keys.has("camera_name") {
        keys.text("camera_name")?
    } else {
        file_stem(name)
    };
    let k = keys.matrix_of::<3, 3>("camera_matrix")?;
    if k == [[0.0; 3]; 3] {
        return Err(InterchangeError::Uncalibrated { file: name.clone() });
    }
    let intrinsics = model::intrinsics_of(&k).map_err(|e| keys.invalid("camera_matrix", e))?;

    // A file without the key is a `plumb_bob` one, by the rule of ROS's own
    // parser.
    let distortion_model = if keys.has("distortion_model") {
        keys.text("distortion_model")?
    } else {
        PLUMB_BOB.to_string()
    };
    let lengths: &[usize] = match distortion_model.as_str() {
        PLUMB_BOB => &[4, 5],
        RATIONAL => &[8, 12, 14],
        EQUIDISTANT => &[4],
        _ => {
            return Err(InterchangeError::UnsupportedModel {
                file: name.clone(),
                key: "distortion_model".into(),
                model: distortion_model,
                supported: [PLUMB_BOB, RATIONAL, EQUIDISTANT].join(", "),
            });
        }
    };
    let values = keys.vector("distortion_coefficients")?;
    if !lengths.contains(&values.len()) {
        return Err(keys.invalid(
            "distortion_coefficients",
            format!(
                "holds {} values; {distortion_model} has {}",
                values.len(),
                lengths
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(" or ")
            ),
        ));
    }
    let projection = if distortion_model == EQUIDISTANT {
        ProjectionKind::Equidistant
    } else {
        ProjectionKind::Pinhole
    };
    super::check_projection(name, Some(projection), options)?;
    let params = if projection == ProjectionKind::Equidistant {
        model::fisheye(intrinsics, &values)
    } else {
        model::opencv_pinhole(intrinsics, &values)
    }
    .map_err(|e| keys.invalid("distortion_coefficients", e))?;

    // The monocular form says nothing the camera matrix does not; any other
    // is a rectification, which a seed has no place for.
    let mut rectification = Vec::new();
    if keys.has("rectification_matrix")
        && keys.matrix_of::<3, 3>("rectification_matrix")? != IDENTITY
    {
        rectification.push("rectification_matrix".to_string());
    }
    if keys.has("projection_matrix") {
        let p = keys.matrix_of::<3, 4>("projection_matrix")?;
        let monocular = p
            .iter()
            .zip(&k)
            .all(|(p, k)| p[..3] == k[..] && p[3] == 0.0);
        if !monocular {
            rectification.push("projection_matrix".to_string());
        }
    }
    rectification.extend(keys.unread());
    Ok(ReadCamera {
        file: name.clone(),
        id,
        image_size,
        params,
        cam_se3_first: None,
        unread: rectification,
    })
}
