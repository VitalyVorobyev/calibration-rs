//! A detected capture and its zero-cover calibration, written once and read by
//! every scan: per view the robot pose and each camera's board points and
//! pixels; per camera its own planar calibration; and the rig fit.

use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use vision_calibration::device_seed::{DeviceSpec, scheimpflug_seed};
use vision_calibration::planar_intrinsics::{
    PlanarIntrinsicsConfig, PlanarIntrinsicsProblem, step_init, step_optimize,
};
use vision_calibration::session::CalibrationSession;
use vision_calibration_bench::detect::{
    detect_rig_extrinsics, detect_rig_handeye, detection_cache,
};
use vision_calibration_bench::manifest::{dataset_spec, resolve_against};
use vision_calibration_bench::registry::{ProblemKind, load_registry};
use vision_calibration_bench::run::tier_b::solve_scheimpflug_seeded;
use vision_calibration_core::{
    CameraParams, CorrespondenceView, Iso3, NoMeta, PlanarDataset, View,
};

use crate::fit::{RigState, SolveCfg, init_rig, solve_rig};
use crate::refract::TargetModel;

/// One camera's detections in one view: board coordinates (metres, on
/// `z = 0`) and the matching pixels.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CamObs {
    pub board: Vec<[f64; 2]>,
    pub px: Vec<[f64; 2]>,
}

/// One rig view.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CapView {
    /// `base_se3_gripper` in metres, when the capture has robot poses.
    pub base_se3_gripper: Option<Iso3>,
    /// Per camera, `None` where it saw no target.
    pub cams: Vec<Option<CamObs>>,
}

/// A detected capture with its zero-cover calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Capture {
    pub id: String,
    pub camera_ids: Vec<String>,
    /// The handeye mode the registry declares (`eye_in_hand`,
    /// `eye_to_hand`), if any.
    pub handeye_mode: Option<String>,
    pub views: Vec<CapView>,
    /// Each camera's own planar calibration (camera and `cam_se3_target` per
    /// view, `None` where it saw no target).
    pub planar_cameras: Vec<CameraParams>,
    pub planar_poses: Vec<Vec<Option<Iso3>>>,
    /// The rig fit at zero cover over all views.
    pub rig: RigState,
}

impl Capture {
    pub fn num_cameras(&self) -> usize {
        self.camera_ids.len()
    }

    pub fn read(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("read capture {}", path.display()))?;
        Ok(serde_json::from_str(&text)?)
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        std::fs::write(path, serde_json::to_string(self)?)?;
        Ok(())
    }
}

fn cam_obs(view: &CorrespondenceView) -> Result<CamObs> {
    let mut board = Vec::with_capacity(view.len());
    for p in &view.points_3d {
        anyhow::ensure!(p.z.abs() < 1e-12, "a non-planar target point");
        board.push([p.x, p.y]);
    }
    let px = view.points_2d.iter().map(|p| [p.x, p.y]).collect();
    Ok(CamObs { board, px })
}

/// Detect `entry_id` of `registry`, calibrate each camera on its own, fit the
/// rig at zero cover, and return the capture.
pub fn prepare(registry: &Path, entry_id: &str, cfg: &SolveCfg) -> Result<Capture> {
    let registry = load_registry(registry)?;
    let entry = registry
        .find(entry_id)
        .with_context(|| format!("no entry {entry_id}"))?
        .clone();
    let spec = dataset_spec(&entry)?;
    let camera_ids: Vec<String> = spec.cameras.iter().map(|c| c.id.clone()).collect();
    let n_cam = camera_ids.len();
    eprintln!("[{entry_id}] detecting {n_cam} cameras");
    let views: Vec<CapView> = match entry.problem {
        ProblemKind::RigHandeye => {
            let detected = detect_rig_handeye(
                &spec,
                &entry.data_root,
                entry.board.as_ref(),
                &detection_cache(),
            )?;
            detected
                .input
                .views
                .iter()
                .map(|v| {
                    Ok(CapView {
                        base_se3_gripper: Some(v.meta.base_se3_gripper),
                        cams: v
                            .obs
                            .cameras
                            .iter()
                            .map(|c| c.as_ref().map(cam_obs).transpose())
                            .collect::<Result<_>>()?,
                    })
                })
                .collect::<Result<_>>()?
        }
        ProblemKind::RigExtrinsics => {
            let detected = detect_rig_extrinsics(
                &spec,
                &entry.data_root,
                entry.board.as_ref(),
                &detection_cache(),
            )?;
            detected
                .input
                .views
                .iter()
                .map(|v| {
                    Ok(CapView {
                        base_se3_gripper: None,
                        cams: v
                            .obs
                            .cameras
                            .iter()
                            .map(|c| c.as_ref().map(cam_obs).transpose())
                            .collect::<Result<_>>()?,
                    })
                })
                .collect::<Result<_>>()?
        }
        other => anyhow::bail!("entry {entry_id}: a rig entry is needed, got {other:?}"),
    };
    let handeye_mode = entry
        .rig_handeye
        .as_ref()
        .and_then(|r| serde_json::to_value(r).ok())
        .and_then(|v| {
            v.get("handeye_mode")
                .and_then(|m| m.as_str().map(String::from))
        });

    // Each camera on its own.
    let device = entry
        .device_spec
        .as_ref()
        .map(|rel| DeviceSpec::from_path(&resolve_against(&entry.data_root, rel)))
        .transpose()
        .context("device spec")?;
    let mut planar_cameras = Vec::with_capacity(n_cam);
    let mut planar_poses = Vec::with_capacity(n_cam);
    for (cam, cam_id) in camera_ids.iter().enumerate() {
        let mut index = Vec::new();
        let mut planar_views = Vec::new();
        for (v, view) in views.iter().enumerate() {
            if let Some(obs) = &view.cams[cam] {
                index.push(v);
                planar_views.push(View::new(correspondences(obs)?, NoMeta));
            }
        }
        let dataset = PlanarDataset::new(planar_views)?;
        eprintln!("[{entry_id}] {cam_id}: planar fit on {} views", index.len());
        let (camera, poses) = if let Some(device) = &device {
            let seed = scheimpflug_seed(device, cam_id)?;
            let solved = solve_scheimpflug_seeded(dataset, seed, cam_id, cfg.backend)?;
            (solved.export.camera, solved.export.cam_se3_target)
        } else {
            let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
            let mut config = PlanarIntrinsicsConfig::default();
            config.solver.backend = cfg.backend;
            session.set_config(config)?;
            session.set_input(dataset)?;
            step_init(&mut session, None)?;
            step_optimize(&mut session, None)?;
            let export = session.export()?;
            (export.camera, export.cam_se3_target)
        };
        let mut per_view = vec![None; views.len()];
        for (k, &v) in index.iter().enumerate() {
            per_view[v] = Some(poses[k]);
        }
        planar_cameras.push(camera);
        planar_poses.push(per_view);
    }

    let mut capture = Capture {
        id: entry_id.to_string(),
        camera_ids,
        handeye_mode,
        views,
        planar_cameras,
        planar_poses,
        rig: RigState::default(),
    };
    let init = init_rig(&capture)?;
    let all: Vec<usize> = (0..capture.views.len()).collect();
    eprintln!("[{entry_id}] rig fit at zero cover");
    let (rig, _) = solve_rig(&capture, &all, &init, TargetModel::NONE, cfg)?;
    capture.rig = rig;
    Ok(capture)
}

/// The correspondences of one camera's observation on the plain board.
pub fn correspondences(obs: &CamObs) -> Result<CorrespondenceView> {
    use vision_calibration_core::{Pt2, Pt3};
    Ok(CorrespondenceView::new(
        obs.board
            .iter()
            .map(|b| Pt3::new(b[0], b[1], 0.0))
            .collect(),
        obs.px.iter().map(|p| Pt2::new(p[0], p[1])).collect(),
    )?)
}
