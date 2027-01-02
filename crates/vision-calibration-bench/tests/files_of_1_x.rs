//! Files that 1.10.1 wrote still open.
//!
//! `tests/written_by_1_10_1/` holds them as they were written: every
//! workflow's default config and a session by the Python package, the npm
//! package's default config (`planar_intrinsics.config.wasm.json`), and a
//! project whose run is from `vcal` and whose config change from Python. Each
//! names the solver that 1.x let a config choose, `solver.backend`.
//! `held_project` holds `k1` and `k2` without a seed, on rendered views of a
//! lens with `k1 = -0.2` and `k2 = 0.05`: `run-001` with the default of 1.x for
//! `intrinsics_init.hold_fixed_k1_k2`, `false`, and `run-002` with `true`.

use std::path::{Path, PathBuf};

use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use vision_calibration::analysis::{CompareRunsOptions, DataRelation};
use vision_calibration::control::RunControl;
use vision_calibration::dataset_runner::{CalibrationConfig, ConfigPatch};
use vision_calibration::laserline_device::LaserlineDeviceConfig;
use vision_calibration::planar_intrinsics::{
    PlanarIntrinsicsConfig, PlanarIntrinsicsProblem, run_calibration,
};
use vision_calibration::project::{
    ImageExclusion, Project, ProjectRunOptions, RunInfo, RunSource, RunState,
};
use vision_calibration::rig_extrinsics::RigExtrinsicsConfig;
use vision_calibration::rig_handeye::RigHandeyeConfig;
use vision_calibration::rig_handeye_laserline::RigHandeyeLaserlineConfig;
use vision_calibration::rig_laserline_device::RigLaserlineDeviceConfig;
use vision_calibration::session::CalibrationSession;
use vision_calibration::single_cam_handeye::SingleCamHandeyeConfig;

fn file(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/written_by_1_10_1")
        .join(name)
}

/// Copies `written_by_1_10_1/<name>` into `to`.
fn copy(name: &str, to: &Path) {
    for entry in std::fs::read_dir(file(name)).unwrap() {
        let entry = entry.unwrap();
        let (name, to) = (
            format!("{name}/{}", entry.file_name().to_str().unwrap()),
            to.join(entry.file_name()),
        );
        if entry.file_type().unwrap().is_dir() {
            std::fs::create_dir(&to).unwrap();
            copy(&name, &to);
        } else {
            std::fs::copy(file(&name), to).unwrap();
        }
    }
}

fn text(name: &str) -> String {
    std::fs::read_to_string(file(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// The default config that 1.10.1 wrote is today's default, and its `backend`
/// is not written again.
fn reads_as_the_default<C: DeserializeOwned + Serialize + Default>(name: &str) {
    let old = text(name);
    assert!(old.contains("\"backend\""), "{name}");
    let config: C = serde_json::from_str(&old).unwrap_or_else(|e| panic!("{name}: {e}"));
    let written = serde_json::to_value(&config).unwrap();
    assert_eq!(
        written,
        serde_json::to_value(C::default()).unwrap(),
        "{name}"
    );
    assert!(!written.to_string().contains("backend"), "{name}");
}

#[test]
fn configs_open() {
    reads_as_the_default::<PlanarIntrinsicsConfig>("planar_intrinsics.config.json");
    reads_as_the_default::<PlanarIntrinsicsConfig>("planar_intrinsics.config.wasm.json");
    reads_as_the_default::<SingleCamHandeyeConfig>("single_cam_handeye.config.json");
    reads_as_the_default::<LaserlineDeviceConfig>("laserline_device.config.json");
    reads_as_the_default::<RigExtrinsicsConfig>("rig_extrinsics.config.json");
    reads_as_the_default::<RigHandeyeConfig>("rig_handeye.config.json");
    reads_as_the_default::<RigLaserlineDeviceConfig>("rig_laserline_device.config.json");
    reads_as_the_default::<RigHandeyeLaserlineConfig>("rig_handeye_laserline.config.json");
}

#[test]
fn another_backend_is_an_error_that_names_the_key() {
    let mut config: Value = serde_json::from_str(&text("planar_intrinsics.config.json")).unwrap();
    for value in [json!("ceres"), json!(null), json!(1)] {
        config["solver"]["backend"] = value;
        let err = serde_json::from_value::<PlanarIntrinsicsConfig>(config.clone()).unwrap_err();
        assert!(err.to_string().contains("solver.backend"), "{err}");
    }
}

/// A session opens with its result and calibrates again.
#[test]
fn a_session_opens() {
    let old = text("planar_intrinsics.session.json");
    assert!(old.contains("\"backend\": \"factrs\""));
    let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::from_json(&old).unwrap();
    assert_eq!(session.config().solver.max_iters, 60);
    let before = session.output().unwrap().params.camera.intrinsics;
    run_calibration(&mut session).unwrap();
    let after = session.output().unwrap().params.camera.intrinsics;
    assert!((after.fx - before.fx).abs() < 1e-6 * before.fx);
    assert!(!session.to_json().unwrap().contains("\"backend\""));
}

/// A project opens with its config change, which loses the `backend` when the
/// project is saved. Its run is listed, and an unchanged config has the digest
/// that the run recorded.
#[test]
fn a_project_and_its_run_open() {
    let dir = tempfile::tempdir().unwrap();
    copy("project", dir.path());
    let mut project = Project::open(dir.path()).unwrap();
    assert!(text("project/calibration-project.toml").contains("backend = \"factrs\""));
    let CalibrationConfig::PlanarIntrinsics(config) = project.config().unwrap() else {
        panic!("a planar project");
    };
    assert_eq!(config.solver.max_iters, 60);
    project.save().unwrap();
    let saved = std::fs::read_to_string(dir.path().join("calibration-project.toml")).unwrap();
    assert!(
        saved.contains("max_iters = 60") && !saved.contains("backend"),
        "{saved}"
    );

    let recorded = config_digest(&project.runs().unwrap()[0]);
    assert_ne!(project.input_digest().unwrap().config, recorded);
    project.spec_mut().config = Default::default();
    assert_eq!(project.input_digest().unwrap().config, recorded);
}

/// The digest of the configuration that the run recorded, by which the run
/// list tells whether the project has changed since.
fn config_digest(run: &RunInfo) -> String {
    let RunState::Recorded(record) = &run.state else {
        panic!("{:?}", run.state);
    };
    let RunSource::Calibrated(source) = &record.source else {
        panic!("a calibrated run");
    };
    source.digest.config.clone()
}

/// Two configurations are the same when they hold `k1` and `k2` alike, whatever
/// the default was and whether the key is written: in the run list, in the
/// comparison's relation and in its configuration changes.
#[test]
fn held_radial_terms_compare_by_what_the_runs_did() {
    let dir = tempfile::tempdir().unwrap();
    copy("held_project", dir.path());
    let project = Project::open(dir.path()).unwrap();
    let calibrate = |patch: &str| {
        let mut options = ProjectRunOptions::new("test");
        options.config_patch = ConfigPatch::from_toml_str(patch).unwrap();
        project
            .calibrate(&options, None, &RunControl::default())
            .unwrap()
    };
    let (old_fit, old_held) = (
        project.run("run-001").unwrap(),
        project.run("run-002").unwrap(),
    );
    let held = calibrate("");
    let named = calibrate("intrinsics_init.hold_fixed_k1_k2 = true");
    let fit = calibrate("intrinsics_init.hold_fixed_k1_k2 = false");

    // The run list: the project, which names no value, now holds the terms.
    let now = project.input_digest().unwrap().config;
    for (run, same) in [
        (&old_fit, false),
        (&old_held, true),
        (&held, true),
        (&named, true),
        (&fit, false),
    ] {
        assert_eq!(config_digest(run) == now, same, "{}", run.id);
    }

    let compare = |a: &RunInfo, b: &RunInfo| {
        project
            .compare_runs(&[&a.id, &b.id], &CompareRunsOptions::new())
            .unwrap()
            .differences
            .remove(0)
    };
    for (old, new) in [(&old_fit, &fit), (&old_held, &held), (&old_held, &named)] {
        let d = compare(old, new);
        assert_eq!(d.config_changes, Some(Vec::new()), "{} {}", old.id, new.id);
        // The corners are the same to the bit only on the machine that made
        // the old runs.
        let data = d.data.unwrap();
        if data.reference_only_features + data.other_only_features == 0 {
            assert_eq!(d.relation, DataRelation::Identical);
        }
    }
    for (old, new) in [(&old_fit, &held), (&old_held, &fit)] {
        let d = compare(old, new);
        assert_ne!(d.relation, DataRelation::Identical, "{} {}", old.id, new.id);
        let changes = d.config_changes.unwrap();
        assert_eq!(changes.len(), 1, "{changes:?}");
        assert!(
            changes[0]
                .path
                .ends_with("intrinsics_init.hold_fixed_k1_k2")
        );
    }

    // Nor is a run on fewer views then a smaller version of the old one.
    let mut fewer = Project::open(dir.path()).unwrap();
    let image = ImageExclusion::new("cam0", "images/view4.png");
    fewer.spec_mut().exclude.images.push(image);
    let fewer = fewer
        .calibrate(
            &ProjectRunOptions::new("test"),
            None,
            &RunControl::default(),
        )
        .unwrap();
    let relation = compare(&old_fit, &fewer).relation;
    assert_eq!(relation, DataRelation::Overlapping);
}
