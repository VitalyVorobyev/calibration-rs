//! A tabular pose file's header read as a column mapping: which column is
//! the pose id, which three hold the translation and which the rotation,
//! with the rotation format the names suggest and the translation units the
//! values suggest.
//!
//! Names are matched case-insensitively, trimmed, with a unit suffix
//! (`x [mm]`, `x_mm`, `x(mm)`) ignored:
//!
//! - pose id: `id`, `pose_id`, `pose`, `index`, `idx`, `frame`, `frame_id`,
//!   `view`, `image`, `img`, `name`, `nr`, `no`, `n`;
//! - translation: `x, y, z`, `tx, ty, tz`, `t_x, t_y, t_z`,
//!   `pos_x, pos_y, pos_z` or `px, py, pz`;
//! - rotation: `a, b, c` (KUKA A, B, C: Z-Y-X Euler angles in degrees),
//!   `qw, qx, qy, qz` (a quaternion: its names decide the format),
//!   `rx, ry, rz` (a rotation vector in radians, as UR writes it) or
//!   `roll, pitch, yaw` (Z-Y-X Euler angles in degrees, listed yaw first).
//!
//! A header maps only when every role is unambiguous: one translation set,
//! one rotation set, at most one id column. Every pre-fill other than a
//! quaternion's format is a suggestion the draft lists in `_unresolved`.

use std::collections::BTreeSet;

use serde_json::Value;

use crate::spec::{PoseColumnMap, RotationFormat, TranslationUnits};

/// What the header of a pose file says.
pub(super) enum PoseHeader {
    /// A matrix file: nothing to map.
    Fixed,
    /// The header maps to no pose columns: a sentence saying why, for a
    /// note.
    Unmapped(String),
    /// The header maps.
    Columns(MappedColumns),
    /// One key of each JSON row holds the whole pose as a 4×4 matrix.
    MatrixField {
        /// The key.
        field: String,
        /// The translation units the matrices' translations suggest.
        units: TranslationUnits,
    },
}

/// A header read as pose columns.
pub(super) struct MappedColumns {
    pub(super) map: PoseColumnMap,
    /// The rotation format the rotation columns' names suggest.
    pub(super) rotation: RotationFormat,
    /// Whether the names decide the rotation format (a quaternion's do; an
    /// Euler or rotation-vector reading is a suggestion).
    pub(super) decided: bool,
    /// The translation units the values suggest.
    pub(super) units: TranslationUnits,
    /// The pose ids, when an id column is mapped.
    pub(super) ids: Option<BTreeSet<String>>,
}

/// A translation larger than this (in any row, any axis) reads as
/// millimetres: a robot reach of more than 10 m is implausible, a tool
/// position of less than 10 mm from the base is too.
const MM_ABOVE: f64 = 10.0;

const ID_NAMES: &[&str] = &[
    "id", "pose_id", "pose", "index", "idx", "frame", "frame_id", "view", "image", "img", "name",
    "nr", "no", "n",
];

const TRANSLATIONS: &[[&str; 3]] = &[
    ["x", "y", "z"],
    ["tx", "ty", "tz"],
    ["t_x", "t_y", "t_z"],
    ["pos_x", "pos_y", "pos_z"],
    ["px", "py", "pz"],
];

/// A rotation's column names, in the order the manifest lists them for the
/// format.
struct Rotation {
    names: &'static [&'static str],
    format: RotationFormat,
}

const ROTATIONS: &[Rotation] = &[
    // KUKA A, B, C: R = Rz(A) Ry(B) Rx(C).
    Rotation {
        names: &["a", "b", "c"],
        format: RotationFormat::EulerZyxDeg,
    },
    // UR's rotation vector.
    Rotation {
        names: &["rx", "ry", "rz"],
        format: RotationFormat::AxisAngleRad,
    },
    // R = Rz(yaw) Ry(pitch) Rx(roll): the Z-Y-X angles are yaw first.
    Rotation {
        names: &["yaw", "pitch", "roll"],
        format: RotationFormat::EulerZyxDeg,
    },
    // A quaternion: listed `qx, qy, qz, qw` or `qw, qx, qy, qz` (below).
    Rotation {
        names: &["qx", "qy", "qz", "qw"],
        format: RotationFormat::QuatXyzw,
    },
];

/// Unit suffixes ignored at the end of a column name.
const UNITS: &[&str] = &[
    "mm",
    "cm",
    "m",
    "millimeters",
    "millimetres",
    "meters",
    "metres",
    "deg",
    "degrees",
    "rad",
    "radians",
];

/// A table read from a pose file: its column names as written, and each
/// row's cells as text.
struct Table {
    columns: Vec<String>,
    /// Whether the first row's cell in each column is a number.
    numeric: Vec<bool>,
    rows: Vec<Vec<String>>,
}

/// Whether a CSV line is all numbers: a pose row, not a header.
pub(super) fn is_number_row(line: &str) -> bool {
    line.split(',')
        .all(|cell| cell.trim().parse::<f64>().is_ok_and(f64::is_finite))
}

/// The header of a CSV pose file: its first non-empty line, unless that
/// line is numbers.
pub(super) fn read_csv(contents: &str) -> PoseHeader {
    let mut lines = contents.lines().filter(|l| !l.trim().is_empty());
    let Some(header) = lines.next() else {
        return PoseHeader::Unmapped("is empty".to_string());
    };
    if is_number_row(header) {
        return PoseHeader::Unmapped(
            "has no header (its first line is numbers), which the runner needs to name the \
             columns: add one"
                .to_string(),
        );
    }
    if header.contains('"') {
        return PoseHeader::Unmapped(format!(
            "has a quoted header ({}), which the runner does not read",
            header.trim()
        ));
    }
    let columns: Vec<String> = header.split(',').map(|c| c.trim().to_string()).collect();
    let rows: Vec<Vec<String>> = lines
        .map(|l| l.split(',').map(|c| c.trim().to_string()).collect())
        .collect();
    let numeric = (0..columns.len())
        .map(|i| {
            rows.first()
                .and_then(|r| r.get(i))
                .is_some_and(|c| c.parse::<f64>().is_ok())
        })
        .collect();
    let table = Table {
        columns,
        numeric,
        rows,
    };
    match map_columns(&table) {
        Ok(mapped) => PoseHeader::Columns(mapped),
        Err(why) => PoseHeader::Unmapped(format!(
            "has the header {}, which {why}",
            table.columns.join(", ")
        )),
    }
}

/// The keys of a JSON or JSONL pose file's rows (`values`, one per pose).
pub(super) fn read_json(values: &[Value]) -> PoseHeader {
    let Some(Value::Object(first)) = values.first() else {
        return PoseHeader::Unmapped("has no JSON object as its first pose".to_string());
    };
    // Scalar keys, as the runner reads them: numbers and strings.
    let columns: Vec<String> = first
        .iter()
        .filter(|(_, v)| v.is_number() || v.is_string())
        .map(|(k, _)| k.clone())
        .collect();
    let numeric = columns.iter().map(|k| first[k].is_number()).collect();
    let rows = values
        .iter()
        .map(|v| {
            columns
                .iter()
                .map(|k| match v.get(k) {
                    Some(Value::Number(n)) => n.to_string(),
                    Some(Value::String(s)) => s.clone(),
                    _ => String::new(),
                })
                .collect()
        })
        .collect();
    let table = Table {
        columns,
        numeric,
        rows,
    };
    let why = match map_columns(&table) {
        Ok(mapped) => return PoseHeader::Columns(mapped),
        Err(why) => why,
    };
    // A row that stores the whole pose as one matrix: one key whose value
    // is 16 numbers, flat or 4×4, in every row.
    let matrices: Vec<&String> = first
        .iter()
        .filter(|(k, _)| {
            values
                .iter()
                .all(|v| v.get(k.as_str()).and_then(matrix_values).is_some())
        })
        .map(|(k, _)| k)
        .collect();
    if let [field] = matrices.as_slice() {
        let largest = values
            .iter()
            .filter_map(|v| v.get(field.as_str()).and_then(matrix_values))
            .flat_map(|m| [m[3], m[7], m[11]])
            .fold(0.0_f64, |acc, t| acc.max(t.abs()));
        return PoseHeader::MatrixField {
            field: (*field).clone(),
            units: units_of(largest),
        };
    }
    let mut keys: Vec<&str> = first.keys().map(String::as_str).collect();
    keys.sort_unstable();
    PoseHeader::Unmapped(if matrices.len() > 1 {
        format!(
            "has the keys {}, more than one of which holds a 4×4 matrix",
            keys.join(", ")
        )
    } else {
        format!("has the keys {}, which {why}", keys.join(", "))
    })
}

/// A JSON value's 16 numbers when it is a 4×4 matrix: flat, or four rows of
/// four.
fn matrix_values(value: &Value) -> Option<Vec<f64>> {
    let Value::Array(outer) = value else {
        return None;
    };
    let flat: Vec<&Value> = if outer.len() == 4 && outer.iter().all(Value::is_array) {
        let rows: Vec<&Vec<Value>> = outer.iter().filter_map(Value::as_array).collect();
        if rows.iter().any(|r| r.len() != 4) {
            return None;
        }
        rows.into_iter().flatten().collect()
    } else {
        outer.iter().collect()
    };
    if flat.len() != 16 {
        return None;
    }
    flat.iter().map(|v| v.as_f64()).collect()
}

/// The units a largest absolute translation suggests.
fn units_of(largest: f64) -> TranslationUnits {
    if largest > MM_ABOVE {
        TranslationUnits::Mm
    } else {
        TranslationUnits::M
    }
}

/// A column name as the vocabulary spells it: lower case, trimmed, without
/// a unit suffix (`x [mm]`, `x(mm)`, `x_mm`, `x mm`).
fn role_name(raw: &str) -> String {
    let mut name = raw.trim().to_ascii_lowercase();
    for (open, close) in [('[', ']'), ('(', ')')] {
        if name.ends_with(close)
            && let Some(at) = name.rfind(open)
            && at > 0
        {
            name.truncate(at);
            name = name.trim_end().to_string();
        }
    }
    for unit in UNITS {
        if let Some(base) = name.strip_suffix(unit)
            && let Some(base) = base.strip_suffix(['_', ' '])
            && !base.trim().is_empty()
        {
            return base.trim().to_string();
        }
    }
    name
}

/// The header of `table` mapped to pose columns, or why it does not map
/// (completing "which …").
fn map_columns(table: &Table) -> Result<MappedColumns, String> {
    let names: Vec<String> = table.columns.iter().map(|c| role_name(c)).collect();
    let at = |name: &str| -> Result<Option<usize>, String> {
        let found: Vec<usize> = (0..names.len()).filter(|&i| names[i] == name).collect();
        match found.as_slice() {
            [] => Ok(None),
            [one] => Ok(Some(*one)),
            _ => Err(format!("has more than one column read as {name}")),
        }
    };
    let all = |set: &[&str]| -> Result<Option<Vec<usize>>, String> {
        let found = set.iter().map(|n| at(n)).collect::<Result<Vec<_>, _>>()?;
        Ok(found.into_iter().collect())
    };

    let mut ids = Vec::new();
    for name in ID_NAMES {
        ids.extend(at(name)?);
    }
    if ids.len() > 1 {
        return Err(format!(
            "has more than one pose-id column ({})",
            ids.iter()
                .map(|&i| table.columns[i].as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }

    let mut translations = Vec::new();
    for set in TRANSLATIONS {
        translations.extend(all(set)?);
    }
    let translation = match translations.as_slice() {
        [] => return Err("names no translation columns (x, y, z or tx, ty, tz)".to_string()),
        [one] => one.clone(),
        _ => return Err("names more than one set of translation columns".to_string()),
    };

    let mut rotations = Vec::new();
    for rotation in ROTATIONS {
        if let Some(cols) = all(rotation.names)? {
            rotations.push((rotation, cols));
        }
    }
    let (rotation, mut rotation_cols) = match rotations.as_slice() {
        [] => {
            return Err(
                "names no rotation columns (a, b, c; qw, qx, qy, qz; rx, ry, rz; or roll, \
                 pitch, yaw)"
                    .to_string(),
            );
        }
        [one] => one.clone(),
        _ => return Err("names more than one set of rotation columns".to_string()),
    };
    let mut format = rotation.format;
    let decided = matches!(format, RotationFormat::QuatXyzw);
    if decided && rotation_cols[3] < rotation_cols[0] {
        // `qw` before `qx` in the file: listed w first, as the file has it.
        rotation_cols.rotate_right(1);
        format = RotationFormat::QuatWxyz;
    }

    if let Some(&i) = translation
        .iter()
        .chain(&rotation_cols)
        .find(|&&i| !table.numeric[i])
    {
        return Err(format!(
            "names a column ({}) that holds no number",
            table.columns[i]
        ));
    }

    let largest = table
        .rows
        .iter()
        .flat_map(|row| translation.iter().filter_map(|&i| row.get(i)))
        .filter_map(|cell| cell.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .fold(0.0_f64, |acc, v| acc.max(v.abs()));
    let id = ids.first().copied();
    let name = |i: usize| table.columns[i].clone();
    let mut map = PoseColumnMap::new(
        name(translation[0]),
        name(translation[1]),
        name(translation[2]),
        rotation_cols.iter().map(|&i| name(i)).collect(),
    );
    map.pose_id = id.map(name);
    Ok(MappedColumns {
        map,
        rotation: format,
        decided,
        units: units_of(largest),
        ids: id.map(|i| {
            table
                .rows
                .iter()
                .filter_map(|row| row.get(i).cloned())
                .collect()
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_suffixes_are_ignored() {
        assert_eq!(role_name(" X [mm] "), "x");
        assert_eq!(role_name("x(mm)"), "x");
        assert_eq!(role_name("pos_x_mm"), "pos_x");
        assert_eq!(role_name("A_deg"), "a");
        assert_eq!(role_name("rx rad"), "rx");
        assert_eq!(role_name("frame_id"), "frame_id");
        assert_eq!(role_name("m"), "m");
        assert_eq!(role_name("[mm]"), "[mm]");
    }
}
