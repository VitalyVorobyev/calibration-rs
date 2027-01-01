//! The forms' schemas and values, from the library this back end links: a
//! topology's config schema and default, the dataset manifest's schema, and
//! a config resolved from a patch. The frontend carries no schema copy, so
//! its forms cannot lag the back end it talks to.

use calib_targets::aruco::builtins;
use calib_targets::chessboard::ChessboardParams;
use calib_targets::core::{DetectorConfig as CornerDetectorConfig, default_chess_config};
use schemars::{JsonSchema, Schema, schema_for};
use serde::{Deserialize, Serialize};
use vision_calibration::dataset::{
    DatasetSpec, ProblemKind, RinggridCenterSpec, UnmatchedCornerSpec,
};
use vision_calibration::dataset_runner::{CalibrationConfig, ConfigPatch};
use vision_calibration::detect::{
    ChessboardConfig as ChessboardDetectorConfig, RadonLocator, SaddlePointRefiner,
};
use vision_calibration::laserline_device::LaserlineDeviceConfig;
use vision_calibration::planar_intrinsics::PlanarIntrinsicsConfig;
use vision_calibration::rig_extrinsics::RigExtrinsicsConfig;
use vision_calibration::rig_handeye::RigHandeyeConfig;
use vision_calibration::rig_handeye_laserline::RigHandeyeLaserlineConfig;
use vision_calibration::rig_laserline_device::RigLaserlineDeviceConfig;
use vision_calibration::single_cam_handeye::SingleCamHandeyeConfig;

use crate::api::{Ctx, ErrorKind, StudioError};

/// A form: the JSON Schema it renders and the value it starts from.
#[derive(Debug, Serialize, JsonSchema)]
pub struct FormSchema {
    /// A JSON Schema (draft 2020-12, as the library emits it).
    pub schema: serde_json::Value,
    /// The value a new form starts from: the type's default.
    pub default: serde_json::Value,
}

/// The config form of the workflow `topology`: the schema of its config
/// (`PlanarIntrinsicsConfig`, `RigHandeyeConfig`, …) and the library's
/// default configuration.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConfigFormArgs {
    pub topology: ProblemKind,
}

pub fn config_form(_: &Ctx, args: ConfigFormArgs) -> Result<FormSchema, StudioError> {
    Ok(FormSchema {
        schema: config_schema(args.topology)?.to_value(),
        default: config_fields(&CalibrationConfig::default_for(args.topology))?,
    })
}

/// The dataset manifest form: the schema of `DatasetSpec` (its ChArUco
/// `dictionary` closed to the dictionaries the detector accepts), the
/// manifest a new setup starts from (one chessboard camera, planar
/// intrinsics), and the values the detector uses for the options a manifest
/// leaves out.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DatasetFormArgs {}

/// The dataset manifest form.
#[derive(Debug, Serialize, JsonSchema)]
pub struct DatasetForm {
    /// The JSON Schema of `DatasetSpec` (draft 2020-12, as the library
    /// emits it), with one addition: the ChArUco target's `dictionary`
    /// carries an `enum` of the ArUco dictionaries the detector accepts.
    pub schema: serde_json::Value,
    /// The manifest a new setup starts from: one camera, a 9 × 6 chessboard
    /// with 25 mm squares, planar intrinsics.
    pub default: serde_json::Value,
    /// What the detector does for each `detector` option the manifest
    /// leaves out (`None` in the manifest means these values).
    pub detector_defaults: DetectorDefaults,
}

/// The effective values of the manifest's `detector` options when it leaves
/// them out, read from the detector and the runner this back end links.
#[derive(Debug, Serialize, JsonSchema)]
pub struct DetectorDefaults {
    /// The corner stage under the ChESS strategy (`chess_corners.strategy`
    /// left out or `"chess"`).
    pub chess: CornerDefaults,
    /// The corner stage under the Radon strategy.
    pub radon: CornerDefaults,
    /// The corner refiners (`chess_corners.refiner`), under either
    /// strategy.
    pub refiner: RefinerDefaults,
    /// The ring-grid detector (`detector.ringgrid`), for a `ringgrid`
    /// target.
    pub ringgrid: RinggridDefaults,
    /// `measure_blur`, for a `chessboard` or `puzzleboard` target: off, as
    /// the detectors start.
    pub measure_blur: bool,
    /// The fewest detected features a view (or a camera's slot in a rig
    /// view) keeps: the runner's floor, the homography minimum. A manifest
    /// value below it is raised to it.
    pub min_features_per_view: usize,
}

/// The corner stage's defaults under one strategy
/// (`detector.chess_corners`).
#[derive(Debug, Serialize, JsonSchema)]
pub struct CornerDefaults {
    /// `chess_corners.threshold_value`: the corner detector's acceptance
    /// threshold. Under ChESS an absolute floor on the raw response; under
    /// Radon a fraction in `(0, 1]` of the frame's maximum response.
    pub threshold_value: f32,
    /// `chess_corners.min_corner_strength`: the grid builder's floor on a
    /// corner's strength, on the strategy's response scale. Radon's scores
    /// are orders of magnitude above ChESS's, so it never binds under Radon.
    pub min_corner_strength: f32,
}

/// The corner refiners' defaults (`chess_corners.refiner`): what a field
/// left out of a refiner's table means.
#[derive(Debug, Serialize, JsonSchema)]
pub struct RefinerDefaults {
    /// `refiner.saddle_point`.
    pub saddle_point: SaddlePointDefaults,
    /// `refiner.radon_locator`.
    pub radon_locator: RadonLocatorDefaults,
}

/// The saddle-point refiner's defaults, in pixels of the input image.
#[derive(Debug, Serialize, JsonSchema)]
pub struct SaddlePointDefaults {
    /// `radius`: the fitted patch's half-size, px.
    pub radius: u32,
    /// `max_offset`: the largest move to the fitted saddle, px.
    pub max_offset: f64,
    /// `det_margin`: the margin on the fitted Hessian's determinant.
    pub det_margin: f64,
    /// `min_abs_det`: the smallest accepted `|det(H)|`.
    pub min_abs_det: f64,
}

/// The Radon locator's defaults.
#[derive(Debug, Serialize, JsonSchema)]
pub struct RadonLocatorDefaults {
    /// `max_distance_px`: how far a Radon corner may lie from the ChESS
    /// corner it locates, px.
    pub max_distance_px: f64,
    /// `threshold_value`: the Radon detection's floor, a fraction of the
    /// frame's strongest response.
    pub threshold_value: f64,
    /// `on_unmatched`: what happens to a corner without a Radon corner.
    pub on_unmatched: UnmatchedCornerSpec,
}

/// The ring-grid detector's defaults (`detector.ringgrid`).
#[derive(Debug, Serialize, JsonSchema)]
pub struct RinggridDefaults {
    /// `ringgrid.center_method`: how a marker's centre is estimated.
    pub center_method: RinggridCenterSpec,
    /// `ringgrid.min_confidence`: the detector's floor on a marker's
    /// confidence, dimensionless in `[0, 1]`.
    pub min_confidence: f64,
}

/// The runner's per-view feature floor. The pipeline keeps it private
/// (`dataset_runner`'s view filter); `the_runner_keeps_a_view_at_the_floor`
/// pins this copy against the runner's behaviour.
const MIN_FEATURES_PER_VIEW: usize = 4;

impl DetectorDefaults {
    /// The defaults of the detector and the runner this back end links.
    #[allow(
        deprecated,
        reason = "the form still serves the deprecated corner options"
    )]
    fn linked() -> Self {
        // The detector's grid-builder floor: `ChessboardParams`' default,
        // which the plain chessboard detector starts from and ChArUco's
        // `CharucoParams::for_board` keeps.
        let min_corner_strength = ChessboardParams::default().min_corner_strength;
        Self {
            chess: CornerDefaults {
                threshold_value: default_chess_config().threshold,
                min_corner_strength,
            },
            radon: CornerDefaults {
                threshold_value: CornerDetectorConfig::radon().threshold,
                min_corner_strength,
            },
            refiner: RefinerDefaults {
                saddle_point: SaddlePointDefaults {
                    radius: SaddlePointRefiner::DEFAULT_RADIUS,
                    max_offset: decimal(SaddlePointRefiner::DEFAULT_MAX_OFFSET),
                    det_margin: decimal(SaddlePointRefiner::DEFAULT_DET_MARGIN),
                    min_abs_det: decimal(SaddlePointRefiner::DEFAULT_MIN_ABS_DET),
                },
                radon_locator: RadonLocatorDefaults {
                    max_distance_px: decimal(RadonLocator::DEFAULT_MAX_DISTANCE_PX),
                    threshold_value: decimal(RadonLocator::DEFAULT_THRESHOLD_VALUE),
                    on_unmatched: UnmatchedCornerSpec::default(),
                },
            },
            ringgrid: RinggridDefaults {
                center_method: RinggridCenterSpec::default(),
                // The floor the `ringgrid` detector starts from; the
                // wrapper raises it only when the manifest sets one.
                min_confidence: decimal(ringgrid::DetectConfig::default().min_confidence),
            },
            // The chessboard detector's (and the PuzzleBoard detector's)
            // starting value.
            measure_blur: ChessboardDetectorConfig::new(1, 1, 1.0).measure_blur,
            min_features_per_view: MIN_FEATURES_PER_VIEW,
        }
    }
}

/// `value` as the `f64` its shortest decimal spells (`0.03`, not the
/// `0.029999999329447746` a widening makes): the number a person typed into
/// a manifest, which the detector narrows back to `value`.
fn decimal(value: f32) -> f64 {
    // An `f32`'s `Display` is its shortest round-trip decimal, a valid `f64`.
    value.to_string().parse().unwrap_or(f64::from(value))
}

pub fn dataset_form(_: &Ctx, _: DatasetFormArgs) -> Result<DatasetForm, StudioError> {
    Ok(DatasetForm {
        schema: with_dictionaries(schema_for!(DatasetSpec).to_value())?,
        detector_defaults: DetectorDefaults::linked(),
        default: serde_json::json!({
            "version": 1,
            "topology": "planar_intrinsics",
            "target": {
                "kind": "chessboard",
                "rows": 9,
                "cols": 6,
                "square_size_m": 0.025
            },
            "cameras": [
                { "id": "cam0", "images": { "kind": "glob", "pattern": "*.png" } }
            ]
        }),
    })
}

/// `schema` (`DatasetSpec`'s) with the ChArUco target's `dictionary` closed
/// to the ArUco dictionaries the detector accepts. The manifest crate keeps
/// it a string, as it does not depend on the detector.
fn with_dictionaries(mut schema: serde_json::Value) -> Result<serde_json::Value, StudioError> {
    let dictionary = schema
        .pointer_mut("/$defs/TargetSpec/oneOf")
        .and_then(serde_json::Value::as_array_mut)
        .and_then(|variants| {
            variants.iter_mut().find(|variant| {
                variant
                    .pointer("/properties/kind/const")
                    .and_then(serde_json::Value::as_str)
                    == Some("charuco")
            })
        })
        .and_then(|charuco| charuco.pointer_mut("/properties/dictionary"))
        .and_then(serde_json::Value::as_object_mut)
        .ok_or_else(|| {
            StudioError::internal("the manifest schema has no ChArUco `dictionary` property")
        })?;
    dictionary.insert(
        "enum".to_owned(),
        serde_json::json!(builtins::BUILTIN_DICTIONARY_NAMES),
    );
    Ok(schema)
}

/// The configuration of the workflow `topology` that `patch` makes from its
/// defaults: tables merge key by key, anything else replaces (the library's
/// rule, as `vcal run --config` applies it), then checked. A field the
/// workflow does not have, or an invalid value, is a `config` error.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResolveConfigArgs {
    pub topology: ProblemKind,
    #[serde(default)]
    pub patch: ConfigPatch,
}

/// A topology's configuration: the config object the form edits (the
/// workflow's `*Config` JSON).
pub type ResolvedConfig = serde_json::Value;

pub fn resolve_config(_: &Ctx, args: ResolveConfigArgs) -> Result<ResolvedConfig, StudioError> {
    let config = CalibrationConfig::patched(args.topology, &args.patch)
        .map_err(|e| StudioError::new(ErrorKind::Config, e.to_string()))?;
    config_fields(&config)
}

/// The configuration changes that make `config` (the workflow `topology`'s
/// config object, as a form edits it) from the library's defaults: the
/// fewest that do, as a project file stores them. The inverse of
/// `resolve_config`; an invalid config is a `config` error.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ConfigPatchArgs {
    pub topology: ProblemKind,
    pub config: serde_json::Value,
}

pub fn config_patch(_: &Ctx, args: ConfigPatchArgs) -> Result<ConfigPatch, StudioError> {
    let tagged = serde_json::json!({ "topology": args.topology, "config": args.config });
    let config: CalibrationConfig = serde_json::from_value(tagged)
        .map_err(|e| StudioError::new(ErrorKind::Config, e.to_string()).on_field("config"))?;
    Ok(ConfigPatch::from_config(&config))
}

/// The schema of `topology`'s config type, as the library emits it.
fn config_schema(topology: ProblemKind) -> Result<Schema, StudioError> {
    Ok(match topology {
        ProblemKind::PlanarIntrinsics => schema_for!(PlanarIntrinsicsConfig),
        ProblemKind::SingleCamHandeye => schema_for!(SingleCamHandeyeConfig),
        ProblemKind::LaserlineDevice => schema_for!(LaserlineDeviceConfig),
        ProblemKind::RigExtrinsics => schema_for!(RigExtrinsicsConfig),
        ProblemKind::RigHandeye => schema_for!(RigHandeyeConfig),
        ProblemKind::RigLaserlineDevice => schema_for!(RigLaserlineDeviceConfig),
        ProblemKind::RigHandeyeLaserline => schema_for!(RigHandeyeLaserlineConfig),
        other => {
            return Err(StudioError::invalid(format!(
                "no config form for the workflow {other:?}"
            )));
        }
    })
}

/// The problem config's own fields: the `config` of the tagged form.
pub(crate) fn config_fields(config: &CalibrationConfig) -> Result<serde_json::Value, StudioError> {
    let tagged = serde_json::to_value(config)
        .map_err(|e| StudioError::internal(format!("serialize the config: {e}")))?;
    match tagged {
        serde_json::Value::Object(mut fields) => fields
            .remove("config")
            .ok_or_else(|| StudioError::internal("a config serializes with its fields")),
        _ => Err(StudioError::internal("a config serializes as an object")),
    }
}

#[cfg(test)]
mod tests {
    #![allow(deprecated, reason = "the deprecated corner options stay tested")]

    use std::path::Path;

    use serde_json::json;
    use vision_calibration::control::RunControl;
    use vision_calibration::dataset::DatasetSpec;
    use vision_calibration::dataset::RinggridCenterSpec;
    use vision_calibration::dataset_runner::{Detection, RejectReason, build_planar_input};
    use vision_calibration::detect::{
        CacheKey, CachedFeatures, CharucoConfig, ChessCornersConfig, ChessboardConfig,
        CornerStrategy, DetectError, DetectionCache, DetectorConfig, Feature, FsDetectionCache,
        GrayImageView, PuzzleboardConfig, RinggridCenterMethod, RinggridConfig,
    };

    use super::{
        DetectorDefaults, MIN_FEATURES_PER_VIEW, RadonLocator, SaddlePointRefiner,
        UnmatchedCornerSpec,
    };
    use crate::api::{Api, ErrorKind};
    use crate::scope::RootScope;

    /// The ChArUco variant's `dictionary` property of a served manifest
    /// schema.
    fn charuco_dictionary(
        schema: &mut serde_json::Value,
    ) -> &mut serde_json::Map<String, serde_json::Value> {
        schema["$defs"]["TargetSpec"]["oneOf"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|variant| variant["properties"]["kind"]["const"] == "charuco")
            .unwrap()["properties"]["dictionary"]
            .as_object_mut()
            .unwrap()
    }

    const TOPOLOGIES: [&str; 7] = [
        "planar_intrinsics",
        "single_cam_handeye",
        "laserline_device",
        "rig_extrinsics",
        "rig_handeye",
        "rig_laserline_device",
        "rig_handeye_laserline",
    ];

    /// The schemas the library publishes (`cargo xtask emit-schemas`).
    fn published(name: &str) -> serde_json::Value {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../schemas")
            .join(format!("{name}.json"));
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
    }

    #[test]
    fn the_forms_are_the_published_schemas_and_defaults() {
        let api = Api::for_tests(RootScope::fixed([]));
        for topology in TOPOLOGIES {
            let form = api
                .invoke("config_form", json!({ "topology": topology }))
                .unwrap();
            let name = format!("{topology}_config");
            assert_eq!(form["schema"], published(&name), "{topology}");
            assert_eq!(
                form["default"],
                published(&format!("{name}.default")),
                "{topology}"
            );
        }
        let form = api.invoke("dataset_form", json!({})).unwrap();
        // The published manifest schema, with the dictionaries added.
        let mut schema = form["schema"].clone();
        let dictionary = charuco_dictionary(&mut schema);
        assert!(dictionary.remove("enum").is_some());
        assert_eq!(schema, published("dataset_spec"));
        assert_eq!(form["default"]["topology"], "planar_intrinsics");
        let err = api
            .invoke("config_form", json!({ "topology": "no_such_workflow" }))
            .unwrap_err();
        assert_eq!(err.kind, ErrorKind::InvalidArgs);
    }

    #[test]
    fn a_patch_resolves_by_the_library_rule() {
        let api = Api::for_tests(RootScope::fixed([]));
        let defaults = api
            .invoke("config_form", json!({ "topology": "planar_intrinsics" }))
            .unwrap()["default"]
            .clone();
        let none = api
            .invoke("resolve_config", json!({ "topology": "planar_intrinsics" }))
            .unwrap();
        assert_eq!(none, defaults);

        let patched = api
            .invoke(
                "resolve_config",
                json!({
                    "topology": "planar_intrinsics",
                    "patch": { "solver": { "max_iters": 7 } }
                }),
            )
            .unwrap();
        assert_eq!(patched["solver"]["max_iters"], 7);
        // A table merges: the solver's other fields keep their defaults.
        let mut expected = defaults.clone();
        expected["solver"]["max_iters"] = json!(7);
        assert_eq!(patched, expected);

        let err = api
            .invoke(
                "resolve_config",
                json!({ "topology": "planar_intrinsics", "patch": { "no_such_field": 1 } }),
            )
            .unwrap_err();
        assert_eq!(err.kind, ErrorKind::Config);
    }

    /// The served dictionaries are exactly the ones the ChArUco detector
    /// accepts: each one configures a detector, a name outside them does not.
    #[test]
    fn the_charuco_dictionary_is_the_detectors_set() {
        let api = Api::for_tests(RootScope::fixed([]));
        let mut form = api.invoke("dataset_form", json!({})).unwrap();
        let names: Vec<String> =
            serde_json::from_value(charuco_dictionary(&mut form["schema"])["enum"].clone())
                .unwrap();
        assert!(names.iter().any(|name| name == "DICT_4X4_50"), "{names:?}");
        let blank = [0u8; 64 * 64];
        let image = GrayImageView::new(64, 64, &blank).unwrap();
        // A 3 × 3-square board needs 4 markers, which every dictionary holds.
        let detect = |name: &str| {
            DetectorConfig::Charuco(CharucoConfig::new(3, 3, 0.02, 0.015, name)).detect(image)
        };
        for name in &names {
            assert!(detect(name).unwrap().is_empty(), "{name}");
        }
        assert!(matches!(
            detect("DICT_NO_SUCH"),
            Err(DetectError::InvalidConfig(_))
        ));
    }

    /// A rendered 6 × 8 chessboard, as a grayscale image.
    fn rendered_board() -> image::GrayImage {
        let document = calib_targets::generate::chessboard_document(6, 8, 20.0);
        let bundle = calib_targets::printable::render_target_bundle(&document).unwrap();
        image::load_from_memory(&bundle.png_bytes)
            .unwrap()
            .to_luma8()
    }

    /// Under each strategy, stating the served corner-stage defaults detects
    /// what leaving them out does; the served values are the sources the
    /// detector starts from.
    #[test]
    fn the_served_corner_defaults_are_the_detectors() {
        let defaults = DetectorDefaults::linked();
        let chess = calib_targets::core::default_chess_config().threshold;
        let radon = calib_targets::core::DetectorConfig::radon().threshold;
        let strength = calib_targets::chessboard::ChessboardParams::default().min_corner_strength;
        assert_eq!(defaults.chess.threshold_value, chess);
        assert_eq!(defaults.radon.threshold_value, radon);
        assert_eq!(defaults.chess.min_corner_strength, strength);
        assert_eq!(defaults.radon.min_corner_strength, strength);

        let board = rendered_board();
        let image = GrayImageView::new(board.width(), board.height(), board.as_raw()).unwrap();
        for (strategy, served) in [
            (CornerStrategy::Chess, &defaults.chess),
            (CornerStrategy::Radon, &defaults.radon),
        ] {
            let mut left_out = ChessCornersConfig::new();
            left_out.strategy = Some(strategy);
            let mut stated = left_out;
            stated.threshold_value = Some(served.threshold_value);
            stated.min_corner_strength = Some(served.min_corner_strength);
            let detect = |corners: ChessCornersConfig| {
                let mut config = ChessboardConfig::new(6, 8, 0.02);
                config.chess_corners = Some(corners);
                DetectorConfig::Chessboard(config).detect(image).unwrap()
            };
            let plain = detect(left_out);
            assert_eq!(plain.len(), 48, "{strategy:?}: every corner of the board");
            assert_eq!(
                format!("{:?}", detect(stated)),
                format!("{plain:?}"),
                "{strategy:?}"
            );
        }
    }

    /// The served refiner defaults are the detector's: stating them detects
    /// what leaving them out does, for each refiner.
    #[test]
    fn the_served_refiner_defaults_are_the_detectors() {
        use vision_calibration::detect::{CornerRefiner, UnmatchedCorner};
        let served = DetectorDefaults::linked().refiner;
        let json = serde_json::to_value(&served).unwrap();
        assert_eq!(
            json,
            json!({
                "saddle_point": {"radius": 2, "max_offset": 1.5, "det_margin": 0.001,
                    "min_abs_det": 0.0001},
                "radon_locator": {"max_distance_px": 1.0, "threshold_value": 0.05,
                    "on_unmatched": "drop"},
            })
        );
        let board = rendered_board();
        let image = GrayImageView::new(board.width(), board.height(), board.as_raw()).unwrap();
        let detect = |refiner: CornerRefiner| {
            let mut corners = ChessCornersConfig::new();
            corners.refiner = Some(refiner);
            let mut config = ChessboardConfig::new(6, 8, 0.02);
            config.chess_corners = Some(corners);
            format!(
                "{:?}",
                DetectorConfig::Chessboard(config).detect(image).unwrap()
            )
        };
        let mut saddle = SaddlePointRefiner::new();
        let left_out = detect(CornerRefiner::SaddlePoint(saddle));
        saddle.radius = Some(served.saddle_point.radius);
        saddle.max_offset = Some(served.saddle_point.max_offset as f32);
        saddle.det_margin = Some(served.saddle_point.det_margin as f32);
        saddle.min_abs_det = Some(served.saddle_point.min_abs_det as f32);
        assert_eq!(detect(CornerRefiner::SaddlePoint(saddle)), left_out);
        let mut radon = RadonLocator::new();
        let left_out = detect(CornerRefiner::RadonLocator(radon));
        radon.max_distance_px = Some(served.radon_locator.max_distance_px as f32);
        radon.threshold_value = Some(served.radon_locator.threshold_value as f32);
        radon.on_unmatched = Some(UnmatchedCorner::Drop);
        assert_eq!(served.radon_locator.on_unmatched, UnmatchedCornerSpec::Drop);
        assert_eq!(detect(CornerRefiner::RadonLocator(radon)), left_out);
    }

    /// The served ring-grid and blur defaults are the detectors': the floor
    /// the `ringgrid` detector starts from for a board, the centre the
    /// wrapper starts from, and blur measurement off; stating the served
    /// floor detects what leaving it out does.
    #[test]
    fn the_served_ringgrid_and_blur_defaults_are_the_detectors() {
        let defaults = DetectorDefaults::linked();
        // A coded hexagonal board: 8 mm pitch, 4.8 / 3.2 mm radii.
        let (pitch, rows, cols, outer, inner, ring) = (8.0, 7, 6, 4.8, 3.2, 1.152);
        let layout =
            ringgrid::TargetLayout::coded_hex(pitch, rows, cols, outer, inner, ring).unwrap();
        let floor = ringgrid::DetectConfig::from_target(layout.clone()).min_confidence;
        // Served as the decimal a manifest spells, which narrows back to it.
        assert_eq!(defaults.ringgrid.min_confidence as f32, floor);
        assert_eq!(
            serde_json::to_value(&defaults).unwrap()["ringgrid"]["min_confidence"],
            json!(floor.to_string().parse::<f64>().unwrap())
        );
        assert_eq!(defaults.ringgrid.center_method, RinggridCenterSpec::Ellipse);
        let left_out = RinggridConfig::new(
            f64::from(pitch) / 1e3,
            rows as u32,
            cols as u32,
            f64::from(outer) / 1e3,
            f64::from(inner) / 1e3,
            f64::from(ring) / 1e3,
        );
        assert_eq!(left_out.center_method, RinggridCenterMethod::Ellipse);
        assert_eq!(left_out.min_confidence, None);
        assert!(!defaults.measure_blur);
        assert!(!ChessboardConfig::new(6, 8, 0.02).measure_blur);
        assert!(!PuzzleboardConfig::new(12, 12, 0.015).measure_blur);

        let options = ringgrid::TargetRenderOptions::default()
            .with_scale_bar(false)
            .with_png_dpi(200.0);
        let board = layout.render_target_png(&options).unwrap();
        let image = GrayImageView::new(board.width(), board.height(), board.as_raw()).unwrap();
        let mut stated = left_out;
        stated.min_confidence = Some(defaults.ringgrid.min_confidence);
        let plain = DetectorConfig::Ringgrid(left_out).detect(image).unwrap();
        assert!(!plain.is_empty(), "the board is detected");
        let floor = DetectorConfig::Ringgrid(stated).detect(image).unwrap();
        assert_eq!(format!("{floor:?}"), format!("{plain:?}"));
    }

    /// The runner keeps a view with `MIN_FEATURES_PER_VIEW` features and
    /// leaves out one with a feature fewer, for too few features, when the
    /// manifest states no floor.
    #[test]
    fn the_runner_keeps_a_view_at_the_floor() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = FsDetectionCache::new(tmp.path().join("cache"));
        let config = DetectorConfig::Chessboard(ChessboardConfig::new(9, 6, 0.025));
        let views = [
            ("floor.png", MIN_FEATURES_PER_VIEW),
            ("under.png", MIN_FEATURES_PER_VIEW - 1),
        ];
        for (name, count) in views {
            std::fs::write(tmp.path().join(name), name.as_bytes()).unwrap();
            // A corner of the board's lattice, `count` of its corners.
            let features: Vec<Feature> = (0..count as u32)
                .map(|i| (i % 2, i / 2))
                .map(|(u, v)| {
                    Feature::new(
                        [40.0 * f64::from(u), 40.0 * f64::from(v)],
                        [0.025 * f64::from(u), 0.025 * f64::from(v), 0.0],
                    )
                })
                .collect();
            let key = CacheKey::for_detection(name.as_bytes(), &config, None);
            cache.put(&key, &CachedFeatures::new(features)).unwrap();
        }
        let spec: DatasetSpec = serde_json::from_value(json!({
            "version": 1,
            "topology": "planar_intrinsics",
            "target": { "kind": "chessboard", "rows": 9, "cols": 6, "square_size_m": 0.025 },
            "cameras": [{
                "id": "cam0",
                "images": { "kind": "list", "paths": views.map(|(name, _)| name) }
            }]
        }))
        .unwrap();
        assert!(spec.detector.is_none());
        let result = build_planar_input(
            &spec,
            tmp.path(),
            Detection::Cached(&cache),
            &RunControl::default(),
        )
        .unwrap();
        assert_eq!(result.view_paths, [tmp.path().join("floor.png")]);
        assert_eq!(result.rejected.len(), 1);
        assert_eq!(result.rejected[0].path, tmp.path().join("under.png"));
        assert_eq!(result.rejected[0].reason, RejectReason::TooFewFeatures);
    }
}
