//! Keys that a manifest no longer takes: those that moved out of its `target`
//! table, and the corner settings that were removed.
//!
//! The target holds the board's geometry and `detector` holds how it is
//! detected. Earlier manifests kept three detection settings under `target`;
//! a manifest that still does is rejected with the key's new place, never
//! read with the setting silently dropped. [`TargetSpecWire`] is the
//! target's serde input: the target's own keys plus the moved ones, so every
//! reader of a manifest (a manifest file, a project file that embeds one,
//! the Python bindings) reports the move the same way.
//!
//! A removed key ([`REMOVED_KEYS`]) is an unknown one to the parser;
//! [`chess_corners`] replaces that error with what to write instead.

use serde::Deserialize;
use serde::de::IgnoredAny;

use crate::spec::{ChessCornersDetectorSpec, RinggridCodingSpec, RinggridLatticeSpec, TargetSpec};

/// Each moved `target` key and its place under `detector`, as dotted paths.
pub(crate) const MOVED_TARGET_KEYS: [(&str, &str); 3] = [
    ("target.center_method", "detector.ringgrid.center_method"),
    ("target.min_confidence", "detector.ringgrid.min_confidence"),
    ("target.measure_blur", "detector.measure_blur"),
];

/// Each removed key, as a dotted path, and what to write instead.
pub(crate) const REMOVED_KEYS: [(&str, &str); 6] = [
    (
        "detector.chess_corners.strategy",
        "leave it out, ChESS is the only corner detector. In place of \"radon\", also leave out \
         its `threshold_value`, which was a fraction of the largest response. For a charuco \
         target set `refiner = { saddle_point = {} }`, and `upscale_2x = true` when its squares \
         are about 35 px or smaller; with squares below about 25 px this can find fewer boards, \
         so compare, and take images with more pixels per square or better focus",
    ),
    (
        "detector.chess_corners.covariance",
        "leave it out, every corner counts alike and the calibration estimates the noise from \
         its residuals",
    ),
    (
        "detector.chess_corners.refiner.radon_locator",
        "write `refiner = { saddle_point = {} }`. For a charuco target whose squares are about \
         35 px or smaller, also set `upscale_2x = true`; with squares below about 25 px this can \
         find fewer boards",
    ),
    (
        "detector.chess_corners.refiner.saddle_point.max_offset",
        "leave it out, it is a constant: 1.5 px",
    ),
    (
        "detector.chess_corners.refiner.saddle_point.det_margin",
        "leave it out, it is a constant: 0.001",
    ),
    (
        "detector.chess_corners.refiner.saddle_point.min_abs_det",
        "leave it out, the constant limit on the determinant (0.001) covers it",
    ),
];

/// The message of a removed key: the one wording every reader reports.
pub(crate) fn removed_message(key: &str, instead: &str) -> String {
    format!("`{key}` was removed: {instead}")
}

/// Reads `detector.chess_corners`. The error for a removed key says what to
/// write instead.
pub(crate) fn chess_corners<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<ChessCornersDetectorSpec>, D::Error> {
    Option::deserialize(deserializer).map_err(|error: D::Error| {
        // serde names the key it does not know in backticks: "unknown field
        // `strategy`, expected ...".
        let message = error.to_string();
        let unknown = message.split_once("unknown ").map(|(_, rest)| rest);
        let key = unknown.and_then(|rest| rest.split('`').nth(1));
        let removed = REMOVED_KEYS
            .iter()
            .find(|(path, _)| path.rsplit('.').next() == key);
        match removed {
            Some((path, instead)) => serde::de::Error::custom(removed_message(path, instead)),
            None => error,
        }
    })
}

/// The moved key among the keys of a `target` table, with its new place.
pub(crate) fn moved_target_key(
    has_key: impl Fn(&str) -> bool,
) -> Option<(&'static str, &'static str)> {
    MOVED_TARGET_KEYS.into_iter().find(|(from, _)| {
        let key = from.strip_prefix("target.").unwrap_or(from);
        has_key(key)
    })
}

/// The message of a moved key: the one wording every reader reports.
pub(crate) fn moved_message(from: &str, to: &str) -> String {
    format!("`{from}` moved to `{to}`")
}

/// Whether a moved key is present, with any value (`null` included).
#[derive(Default)]
pub(crate) struct Moved(bool);

impl<'de> Deserialize<'de> for Moved {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        IgnoredAny::deserialize(deserializer).map(|_| Self(true))
    }
}

/// [`TargetSpec`] as read: its fields, and the moved keys, which are
/// accepted by the parser only to be refused by name.
#[derive(Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", deny_unknown_fields)]
pub(crate) enum TargetSpecWire {
    Chessboard {
        rows: u32,
        cols: u32,
        square_size_m: f64,
        #[serde(default)]
        measure_blur: Moved,
    },
    Charuco {
        rows: u32,
        cols: u32,
        square_size_m: f64,
        marker_size_m: f64,
        dictionary: String,
    },
    Puzzleboard {
        layout: String,
        cell_size_m: f64,
        #[serde(default)]
        origin_row: u32,
        #[serde(default)]
        origin_col: u32,
        #[serde(default)]
        measure_blur: Moved,
    },
    Ringgrid {
        pitch_m: f64,
        rows: u32,
        long_row_cols: u32,
        marker_outer_radius_m: f64,
        marker_inner_radius_m: f64,
        #[serde(default)]
        marker_ring_width_m: f64,
        #[serde(default)]
        lattice: RinggridLatticeSpec,
        #[serde(default)]
        coding: RinggridCodingSpec,
        #[serde(default)]
        center_method: Moved,
        #[serde(default)]
        min_confidence: Moved,
    },
}

impl TryFrom<TargetSpecWire> for TargetSpec {
    type Error = String;

    fn try_from(wire: TargetSpecWire) -> Result<Self, Self::Error> {
        // A moved key that is present refuses the target, by name.
        let refuse = |key: &str, moved: &Moved| match moved
            .0
            .then(|| moved_target_key(|k| k == key))
            .flatten()
        {
            Some((from, to)) => Err(moved_message(from, to)),
            None => Ok(()),
        };
        Ok(match wire {
            TargetSpecWire::Chessboard {
                rows,
                cols,
                square_size_m,
                measure_blur,
            } => {
                refuse("measure_blur", &measure_blur)?;
                TargetSpec::Chessboard {
                    rows,
                    cols,
                    square_size_m,
                }
            }
            TargetSpecWire::Charuco {
                rows,
                cols,
                square_size_m,
                marker_size_m,
                dictionary,
            } => TargetSpec::Charuco {
                rows,
                cols,
                square_size_m,
                marker_size_m,
                dictionary,
            },
            TargetSpecWire::Puzzleboard {
                layout,
                cell_size_m,
                origin_row,
                origin_col,
                measure_blur,
            } => {
                refuse("measure_blur", &measure_blur)?;
                TargetSpec::Puzzleboard {
                    layout,
                    cell_size_m,
                    origin_row,
                    origin_col,
                }
            }
            TargetSpecWire::Ringgrid {
                pitch_m,
                rows,
                long_row_cols,
                marker_outer_radius_m,
                marker_inner_radius_m,
                marker_ring_width_m,
                lattice,
                coding,
                center_method,
                min_confidence,
            } => {
                refuse("center_method", &center_method)?;
                refuse("min_confidence", &min_confidence)?;
                TargetSpec::Ringgrid {
                    pitch_m,
                    rows,
                    long_row_cols,
                    marker_outer_radius_m,
                    marker_inner_radius_m,
                    marker_ring_width_m,
                    lattice,
                    coding,
                }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DatasetSpec;

    const RINGGRID: &str = r#""kind":"ringgrid","pitch_m":0.02,"rows":5,"long_row_cols":5,
        "marker_outer_radius_m":0.006,"marker_inner_radius_m":0.003,"marker_ring_width_m":0.001"#;
    const CHESSBOARD: &str = r#""kind":"chessboard","rows":5,"cols":7,"square_size_m":0.03"#;
    const PUZZLEBOARD: &str = r#""kind":"puzzleboard","layout":"puzzle_12x12","cell_size_m":0.012"#;

    /// Every moved key, on every target that had it, is refused by name with
    /// its new place, whatever its value.
    #[test]
    fn a_moved_key_names_its_new_place() {
        let cases = [
            (
                RINGGRID,
                r#""center_method":"photometric""#,
                "detector.ringgrid.center_method",
            ),
            (
                RINGGRID,
                r#""center_method":"ellipse""#,
                "detector.ringgrid.center_method",
            ),
            (
                RINGGRID,
                r#""min_confidence":0.17"#,
                "detector.ringgrid.min_confidence",
            ),
            (
                RINGGRID,
                r#""min_confidence":"bogus""#,
                "detector.ringgrid.min_confidence",
            ),
            (
                RINGGRID,
                r#""min_confidence":null"#,
                "detector.ringgrid.min_confidence",
            ),
            (
                CHESSBOARD,
                r#""measure_blur":true"#,
                "detector.measure_blur",
            ),
            (
                CHESSBOARD,
                r#""measure_blur":false"#,
                "detector.measure_blur",
            ),
            (
                PUZZLEBOARD,
                r#""measure_blur":true"#,
                "detector.measure_blur",
            ),
        ];
        for (target, extra, to) in cases {
            let json = format!("{{{target},{extra}}}");
            let err = serde_json::from_str::<TargetSpec>(&json)
                .unwrap_err()
                .to_string();
            assert!(err.contains(&format!("moved to `{to}`")), "{json}: {err}");
        }
    }

    /// The same in a TOML manifest, where the error points at the target.
    #[test]
    fn a_moved_key_in_a_toml_manifest() {
        let text = r#"
version = 1
topology = "planar_intrinsics"

[[cameras]]
id = "cam0"
images = { kind = "glob", pattern = "*.png" }

[target]
kind = "ringgrid"
pitch_m = 0.02
rows = 5
long_row_cols = 5
marker_outer_radius_m = 0.006
marker_inner_radius_m = 0.003
marker_ring_width_m = 0.001
min_confidence = 0.17
"#;
        let err = toml::from_str::<DatasetSpec>(text).unwrap_err().to_string();
        assert!(
            err.contains("`target.min_confidence` moved to `detector.ringgrid.min_confidence`"),
            "{err}"
        );
    }

    /// A key that never belonged to a target is an error too, and a key of
    /// another target family is not taken for a moved one.
    #[test]
    fn an_unknown_target_key_is_an_error() {
        for (target, extra) in [
            (CHESSBOARD, r#""bogus":1"#),
            (RINGGRID, r#""measure_blur":true"#),
            (PUZZLEBOARD, r#""min_confidence":0.2"#),
            (
                r#""kind":"charuco","rows":5,"cols":7,"square_size_m":0.03,"marker_size_m":0.02,"dictionary":"DICT_4X4_50""#,
                r#""measure_blur":true"#,
            ),
        ] {
            let json = format!("{{{target},{extra}}}");
            let err = serde_json::from_str::<TargetSpec>(&json)
                .unwrap_err()
                .to_string();
            assert!(err.contains("unknown field"), "{json}: {err}");
        }
    }

    /// Without a moved key every target reads as before and writes back the
    /// keys it was read with.
    #[test]
    fn targets_without_moved_keys_round_trip() {
        for target in [RINGGRID, CHESSBOARD, PUZZLEBOARD] {
            let json = format!("{{{target}}}");
            let value: serde_json::Value = serde_json::from_str(&json).unwrap();
            let spec: TargetSpec = serde_json::from_value(value.clone()).unwrap();
            assert_eq!(serde_json::to_value(&spec).unwrap(), value);
        }
    }

    /// A manifest with `corners` as its `detector.chess_corners`, refused:
    /// the messages from JSON and from TOML.
    fn refused(corners: serde_json::Value) -> [String; 2] {
        let manifest = serde_json::json!({
            "version": 1,
            "topology": "planar_intrinsics",
            "cameras": [{ "id": "cam0", "images": { "kind": "glob", "pattern": "*.png" } }],
            "target": { "kind": "chessboard", "rows": 5, "cols": 7, "square_size_m": 0.03 },
            "detector": { "chess_corners": corners },
        });
        let json = manifest.to_string();
        let toml = toml::to_string(&manifest).unwrap();
        [
            serde_json::from_str::<DatasetSpec>(&json)
                .expect_err(&json)
                .to_string(),
            toml::from_str::<DatasetSpec>(&toml)
                .expect_err(&toml)
                .to_string(),
        ]
    }

    /// Every removed key is refused by name with what to write instead, in
    /// JSON and in TOML. The keys are written out, so that none can leave
    /// [`REMOVED_KEYS`] unnoticed.
    #[test]
    fn a_removed_key_says_what_to_write_instead() {
        use serde_json::json;
        let saddle = |key: &str| json!({ "refiner": { "saddle_point": { key: 1.0 } } });
        let cases = [
            ("strategy", json!({ "strategy": "radon" })),
            ("covariance", json!({ "covariance": {} })),
            (
                "refiner.radon_locator",
                json!({ "refiner": { "radon_locator": {} } }),
            ),
            ("refiner.saddle_point.max_offset", saddle("max_offset")),
            ("refiner.saddle_point.det_margin", saddle("det_margin")),
            ("refiner.saddle_point.min_abs_det", saddle("min_abs_det")),
        ];
        assert_eq!(cases.len(), REMOVED_KEYS.len());
        for (key, corners) in cases {
            for err in refused(corners) {
                let named = format!("`detector.chess_corners.{key}` was removed: ");
                assert!(err.contains(&named), "{key}: {err}");
            }
        }
    }

    /// A second refiner is an error in either order, and a removed one keeps
    /// its message.
    #[test]
    fn two_refiners_are_an_error() {
        let removed = "`detector.chess_corners.refiner.radon_locator` was removed: ";
        for (a, b, message) in [
            ("center_of_mass", "saddle_point", "one refiner"),
            ("center_of_mass", "radon_locator", removed),
            ("saddle_point", "typo", "`typo`"),
        ] {
            // Texts, not values: a JSON value would sort the two keys.
            for (first, second) in [(a, b), (b, a)] {
                let json = format!(r#"{{"refiner":{{"{first}":{{}},"{second}":{{}}}}}}"#);
                let toml = format!("refiner = {{ {first} = {{}}, {second} = {{}} }}");
                #[derive(Debug, Deserialize)]
                struct Detector {
                    #[serde(rename = "chess_corners", deserialize_with = "chess_corners")]
                    _corners: Option<ChessCornersDetectorSpec>,
                }
                let from_json =
                    serde_json::from_str::<Detector>(&format!(r#"{{"chess_corners":{json}}}"#));
                let from_toml = toml::from_str::<Detector>(&format!("[chess_corners]\n{toml}"));
                for err in [
                    from_json.expect_err(&json).to_string(),
                    from_toml.expect_err(&toml).to_string(),
                ] {
                    assert!(err.contains(message), "{first}, {second}: {err}");
                }
            }
        }
    }

    /// A key that never was a corner setting keeps the parser's own error.
    #[test]
    fn an_unknown_corner_key_is_an_error() {
        let err = serde_json::from_str::<crate::DetectorSpec>(
            r#"{"chess_corners":{"refiner":{"saddle_point":{"r":1}}}}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("unknown field `r`"), "{err}");
    }
}
