//! `diagnose handeye`: hand-eye ablations of one entry.

use super::*;

/// Arguments for `diagnose handeye`.
#[derive(Parser)]
pub(super) struct DiagnoseHandeyeArgs {
    /// Dataset id to diagnose.
    #[arg(long)]
    dataset: String,
    /// Where the datasets come from.
    #[command(flatten)]
    datasets: DatasetSources,
}

pub(super) fn cmd_diagnose_handeye(args: &DiagnoseHandeyeArgs) -> Result<()> {
    let entry = args.datasets.find(&args.dataset)?;
    anyhow::ensure!(
        matches!(
            entry.problem,
            ProblemKind::SingleCamHandeye | ProblemKind::RigHandeye
        ),
        "diagnose handeye supports single_cam_handeye and rig_handeye datasets"
    );

    let cases = handeye_cases(&entry);
    println!("# Hand-Eye Diagnostic: {}\n", entry.id);
    println!(
        "| case | status | intrinsic mean | hand-eye mean | ratio | robot trans mean/max | robot rot mean/max | note |"
    );
    println!("|---|---|---:|---:|---:|---:|---:|---|");
    for (name, case_entry) in cases {
        match run_dataset_record(&case_entry) {
            Ok(record) => {
                let (floor, constrained) = handeye_level_means(&record);
                let robot_trans = record
                    .robot_corrections
                    .as_ref()
                    .map(|r| {
                        let flag = if r.exceeds_prior { " !" } else { "" };
                        format!("{:.3}/{:.3} mm{}", r.mean_trans_mm, r.max_trans_mm, flag)
                    })
                    .unwrap_or_else(|| "-".to_string());
                let robot_rot = record
                    .robot_corrections
                    .as_ref()
                    .map(|r| {
                        let flag = if r.exceeds_prior { " !" } else { "" };
                        format!("{:.3}/{:.3} deg{}", r.mean_rot_deg, r.max_rot_deg, flag)
                    })
                    .unwrap_or_else(|| "-".to_string());
                println!(
                    "| {} | ok | {} | {} | {} | {} | {} |  |",
                    name,
                    fmt_opt(floor),
                    fmt_opt(constrained),
                    fmt_ratio(constrained, floor),
                    robot_trans,
                    robot_rot
                );
            }
            Err(err) => {
                println!(
                    "| {} | fail | - | - | - | - | - | {} |",
                    name,
                    escape_md(&err.to_string())
                );
            }
        }
    }
    Ok(())
}

pub(super) fn handeye_cases(entry: &BenchEntry) -> Vec<(&'static str, BenchEntry)> {
    let mut cases = Vec::new();
    cases.push(("default", entry.clone()));

    let mut alternate_mode = entry.clone();
    if set_alternate_handeye_mode(&mut alternate_mode) {
        cases.push(("alternate_handeye_mode", alternate_mode));
    }

    let mut no_refine = entry.clone();
    set_robot_ba(&mut no_refine, Some(false), None, None);
    cases.push(("robot_refine_off", no_refine));

    let mut loose = entry.clone();
    set_robot_ba(
        &mut loose,
        Some(true),
        Some(5.0_f64.to_radians()),
        Some(0.010),
    );
    cases.push(("loose_robot_prior", loose));

    let mut final_rig_held = entry.clone();
    if set_final_rig_held(&mut final_rig_held) {
        cases.push(("final_rig_tilt_held", final_rig_held));
    }

    if matches!(entry.problem, ProblemKind::RigHandeye) {
        let mut unseeded = entry.clone();
        unseeded.seed = Some(ManualInitSeed(serde_json::json!({})));
        cases.push(("manual_seed_off", unseeded));

        let mut seeded = entry.clone();
        seeded.seed = Some(scheimpflug_rig_nominal_seed(entry));
        cases.push(("manual_seed_fx2000_centered", seeded));

        for threshold in [20.0_f32, 30.0, 40.0] {
            let mut threshold_case = entry.clone();
            set_chess_threshold(&mut threshold_case, threshold);
            cases.push((threshold_case_name(threshold), threshold_case));
        }

        let mut tangential_fixed = entry.clone();
        set_rig_distortion_and_tilt_masks(&mut tangential_fixed, true, false);
        cases.push(("p1p2_fixed_tau_free", tangential_fixed));

        let mut tangential_free = entry.clone();
        set_rig_distortion_and_tilt_masks(&mut tangential_free, false, false);
        cases.push(("p1p2_free_tau_free", tangential_free));

        let mut tau_fixed = entry.clone();
        set_rig_distortion_and_tilt_masks(&mut tau_fixed, true, true);
        cases.push(("p1p2_fixed_tau_fixed", tau_fixed));
    }

    if entry.robot_poses.is_some() {
        let mut inverse = entry.clone();
        invert_robot_pose_convention(&mut inverse);
        cases.push(("pose_convention_inverted", inverse));

        let mut alternate_inverse = entry.clone();
        if set_alternate_handeye_mode(&mut alternate_inverse) {
            invert_robot_pose_convention(&mut alternate_inverse);
            cases.push(("alternate_mode_inverted_pose", alternate_inverse));
        }
    }

    cases
}

pub(super) fn threshold_case_name(threshold: f32) -> &'static str {
    match threshold as i32 {
        20 => "chess_abs20",
        30 => "chess_abs30",
        40 => "chess_abs40",
        _ => "chess_abs_custom",
    }
}

pub(super) fn set_chess_threshold(entry: &mut BenchEntry, threshold: f32) {
    let mut chess = ChessCornersDetectorSpec::default();
    chess.threshold_value = Some(threshold);
    entry
        .detector
        .get_or_insert_with(DetectorOverride::default)
        .chess_corners = Some(chess);
}

pub(super) fn set_rig_distortion_and_tilt_masks(
    entry: &mut BenchEntry,
    fix_tangential: bool,
    fix_scheimpflug: bool,
) {
    let overrides = entry
        .rig_handeye
        .get_or_insert_with(RigHandeyeOverride::default);
    let names = |n: &[&str]| Some(n.iter().map(|s| s.to_string()).collect());
    let mut camera = CameraConfig::new(CameraModelSpec::pinhole(
        DistortionKind::BrownConrady5,
        SensorKind::Scheimpflug,
    ));
    camera.fix = CameraFix::default();
    camera.fix.distortion = names(if fix_tangential {
        &["k3", "p1", "p2"]
    } else {
        &["k3"]
    });
    camera.fix.sensor = names(if fix_scheimpflug {
        &["tilt_x", "tilt_y"]
    } else {
        &[]
    });
    overrides.camera = Some(camera);
    overrides.refine_sensor = Some(false);
}

pub(super) fn scheimpflug_rig_nominal_seed(entry: &BenchEntry) -> ManualInitSeed {
    let (cx, cy) = entry
        .cameras
        .first()
        .and_then(|cam| cam.tile)
        .map(|[_x, _y, w, h]| (f64::from(w) * 0.5, f64::from(h) * 0.5))
        .or_else(|| {
            entry
                .cameras
                .first()
                .and_then(|cam| cam.expected_size)
                .map(|[w, h]| (f64::from(w) * 0.5, f64::from(h) * 0.5))
        })
        .unwrap_or((360.0, 270.0));
    let intrinsics: Vec<_> = entry
        .cameras
        .iter()
        .map(|_| serde_json::json!({"fx": 2000.0, "fy": 2000.0, "cx": cx, "cy": cy}))
        .collect();
    let distortion: Vec<_> = entry
        .cameras
        .iter()
        .map(|_| serde_json::json!({"type": "brown_conrady5", "k1": 0.0, "k2": 0.0, "k3": 0.0, "p1": 0.0, "p2": 0.0, "iters": 8}))
        .collect();
    let sensors: Vec<_> = entry
        .cameras
        .iter()
        .map(|_| serde_json::json!({"tilt_x": 0.0, "tilt_y": 0.0}))
        .collect();
    ManualInitSeed(serde_json::json!({
        "per_cam_intrinsics": intrinsics,
        "per_cam_distortion": distortion,
        "per_cam_sensors": sensors,
    }))
}

/// The final rig hand-eye stage holding the extrinsics and the sensor tilts
/// at the rig stage's estimates (the defaults refine both).
pub(super) fn set_final_rig_held(entry: &mut BenchEntry) -> bool {
    if !matches!(entry.problem, ProblemKind::RigHandeye) {
        return false;
    }
    let overrides = entry
        .rig_handeye
        .get_or_insert_with(RigHandeyeOverride::default);
    let mut ba = overrides.handeye_optimize.clone().unwrap_or_default();
    ba.refine_cam_se3_rig = Some(false);
    ba.refine_sensor = Some(false);
    overrides.handeye_optimize = Some(ba);
    true
}

pub(super) fn invert_robot_pose_convention(entry: &mut BenchEntry) {
    if let Some(src) = entry.robot_poses.as_mut() {
        src.convention = "gripper_se3_base".to_string();
    }
}

pub(super) fn set_alternate_handeye_mode(entry: &mut BenchEntry) -> bool {
    match entry.problem {
        ProblemKind::SingleCamHandeye => {
            let overrides = entry
                .single_cam_handeye
                .get_or_insert_with(SingleCamHandeyeOverride::default);
            overrides.handeye_mode = Some(
                match overrides
                    .handeye_mode
                    .unwrap_or(BenchHandeyeMode::EyeInHand)
                {
                    BenchHandeyeMode::EyeInHand => BenchHandeyeMode::EyeToHand,
                    BenchHandeyeMode::EyeToHand => BenchHandeyeMode::EyeInHand,
                },
            );
            true
        }
        ProblemKind::RigHandeye => {
            let overrides = entry
                .rig_handeye
                .get_or_insert_with(RigHandeyeOverride::default);
            overrides.handeye_mode = Some(
                match overrides
                    .handeye_mode
                    .unwrap_or(BenchHandeyeMode::EyeInHand)
                {
                    BenchHandeyeMode::EyeInHand => BenchHandeyeMode::EyeToHand,
                    BenchHandeyeMode::EyeToHand => BenchHandeyeMode::EyeInHand,
                },
            );
            true
        }
        _ => false,
    }
}

pub(super) fn set_robot_ba(
    entry: &mut BenchEntry,
    refine_robot_poses: Option<bool>,
    robot_rot_sigma: Option<f64>,
    robot_trans_sigma: Option<f64>,
) {
    let ba = HandeyeOptimizeOverride {
        refine_robot_poses,
        refine_cam_se3_rig: None,
        refine_sensor: None,
        robot_rot_sigma,
        robot_trans_sigma,
    };
    match entry.problem {
        ProblemKind::SingleCamHandeye => {
            let overrides = entry
                .single_cam_handeye
                .get_or_insert_with(SingleCamHandeyeOverride::default);
            overrides.handeye_optimize = Some(ba);
        }
        ProblemKind::RigHandeye => {
            let overrides = entry
                .rig_handeye
                .get_or_insert_with(RigHandeyeOverride::default);
            overrides.handeye_optimize = Some(ba);
        }
        _ => {}
    }
}

pub(super) fn handeye_level_means(record: &BenchRecord) -> (Option<f64>, Option<f64>) {
    let Some(report) = &record.reproj_report else {
        return (None, None);
    };
    let floor = report
        .levels
        .iter()
        .find(|l| l.level == ReprojLevel::Intrinsic)
        .map(|l| l.overall.mean);
    let constrained = report
        .levels
        .iter()
        .rev()
        .find(|l| l.level == ReprojLevel::Handeye)
        .map(|l| l.overall.mean);
    (floor, constrained)
}

pub(super) fn fmt_ratio(num: Option<f64>, den: Option<f64>) -> String {
    match (num, den) {
        (Some(num), Some(den)) if den > 0.0 => format!("{:.3}", num / den),
        _ => "-".to_string(),
    }
}

pub(super) fn escape_md(s: &str) -> String {
    s.replace('|', "\\|").replace('\n', " ")
}
