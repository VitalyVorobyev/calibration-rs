//! The `report` subcommand: a stored BenchRecord as Markdown.

use super::*;

/// Arguments for the `report` subcommand.
#[derive(Parser)]
pub(super) struct ReportArgs {
    /// Path to a BenchRecord JSON file produced by `run`.
    record: Option<String>,
}

pub(super) fn cmd_report(args: &ReportArgs) -> Result<()> {
    let record = read_record(args.record.as_deref())?;
    println!("{}", render_markdown_report(&record));
    Ok(())
}

pub(super) fn read_record(path: Option<&str>) -> Result<BenchRecord> {
    let mut text = String::new();
    match path {
        Some(path) => {
            text = std::fs::read_to_string(path).with_context(|| format!("read {path}"))?;
        }
        None => {
            std::io::stdin()
                .read_to_string(&mut text)
                .context("read BenchRecord JSON from stdin")?;
        }
    }
    serde_json::from_str(&text).context("parse BenchRecord JSON")
}

pub(super) fn render_markdown_report(record: &BenchRecord) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "# Benchmark Report: {}\n\n",
        record.ident.dataset_id
    ));
    out.push_str(&format!(
        "- problem: `{}`\n- converged: `{}`\n- reported mean reprojection: {:.5} px\n",
        record.ident.problem, record.convergence.converged, record.fit.reported_mean_reproj_px
    ));
    out.push_str(&format!(
        "- timing: init={} ms, optimize={} ms, detection={} ms, total={} ms\n",
        record.timing.init_ms,
        record.timing.optimize_ms,
        record.timing.detection_ms,
        record.timing.total_ms
    ));

    if let Some(report) = &record.reproj_report {
        out.push_str("\n## Reprojection Levels\n\n");
        out.push_str("| level | mean | rms | p95 | max | count |\n");
        out.push_str("|---|---:|---:|---:|---:|---:|\n");
        for level in &report.levels {
            out.push_str(&format!(
                "| {:?} | {:.5} | {:.5} | {:.5} | {:.5} | {} |\n",
                level.level,
                level.overall.mean,
                level.overall.rms,
                level.overall.p95,
                level.overall.max,
                level.overall.count
            ));
        }
        if !report.gaps.is_empty() {
            out.push_str("\n## Level Gaps\n\n");
            out.push_str("| from | to | delta px | ratio prev | ratio floor |\n");
            out.push_str("|---|---|---:|---:|---:|\n");
            for gap in &report.gaps {
                out.push_str(&format!(
                    "| {:?} | {:?} | {:.5} | {} | {} |\n",
                    gap.from,
                    gap.to,
                    gap.mean_delta_px,
                    fmt_opt(gap.ratio_to_previous),
                    fmt_opt(gap.ratio_to_intrinsic)
                ));
            }
        }
    }

    if let Some(detection) = &record.detection {
        out.push_str("\n## Detection\n\n");
        out.push_str("| camera | used / total | features | coverage |\n");
        out.push_str("|---|---:|---:|---:|\n");
        for stat in &detection.per_camera {
            out.push_str(&format!(
                "| {} | {} / {} | {} / {} | {:.2}% |\n",
                stat.camera_id,
                stat.images_used,
                stat.images_total,
                stat.features_detected,
                stat.features_expected,
                stat.coverage_pct
            ));
        }
    }

    if let Some(laser) = &record.laser {
        out.push_str("\n## Laser Extraction\n\n");
        out.push_str(&format!(
            "- total points: {}\n- images used: {}\n- extraction: {} ms\n\n",
            laser.total_points, laser.total_images_used, laser.extract_ms
        ));
        out.push_str("| camera | used / total | points | extract ms |\n");
        out.push_str("|---|---:|---:|---:|\n");
        for stat in &laser.per_camera {
            out.push_str(&format!(
                "| {} | {} / {} | {} | {} |\n",
                stat.camera_id,
                stat.images_used,
                stat.images_total,
                stat.points_extracted,
                stat.extract_ms
            ));
        }
    }

    if let Some(robot) = &record.robot_corrections {
        out.push_str("\n## Robot Pose Corrections\n\n");
        out.push_str("| count | mean rot | max rot | mean trans | max trans | prior flag |\n");
        out.push_str("|---:|---:|---:|---:|---:|---|\n");
        let flag = if robot.exceeds_prior {
            "exceeds prior"
        } else {
            "within prior"
        };
        out.push_str(&format!(
            "| {} | {:.3} deg | {:.3} deg | {:.3} mm | {:.3} mm | {} |\n",
            robot.count,
            robot.mean_rot_deg,
            robot.max_rot_deg,
            robot.mean_trans_mm,
            robot.max_trans_mm,
            flag
        ));
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use vision_calibration_bench::record::{
        BENCH_SCHEMA_VERSION, CompactLevelReport, CompactReprojReport, Convergence, Detection,
        DetectionStat, Fit, Ident, LaserCamStat, LaserMetrics, ReprojLevelGap,
        RobotCorrectionSummary, Timing,
    };
    use vision_calibration_core::{FeatureResidualHistogram, ReprojectionStats};
    use vision_calibration_optim::SolveReport;
    use vision_calibration_pipeline::analysis::LevelStats;

    #[test]
    fn report_renderer_includes_quality_sections() {
        let stats = ReprojectionStats::from_errors(&[0.8, 1.0, 1.2]);
        let level_stats = LevelStats {
            mean: 1.0,
            median: 1.0,
            rms: 1.01,
            p95: 1.19,
            max: 1.2,
            count: 3,
        };
        let record = BenchRecord {
            ident: Ident {
                dataset_id: "ds".to_string(),
                problem: "rig_handeye".to_string(),
                tier: "b".to_string(),
                git_sha: "abc".to_string(),
                timestamp_rfc3339: "0".to_string(),
                config_hash: 0,
                bench_schema_version: BENCH_SCHEMA_VERSION,
                features: vec!["tier-b".to_string()],
            },
            convergence: Convergence {
                init_ok: true,
                converged: true,
                report: SolveReport::new(1.0, 2),
            },
            fit: Fit {
                overall: stats,
                per_camera: vec![stats],
                per_camera_hist: vec![FeatureResidualHistogram::default()],
                reported_mean_reproj_px: 1.2,
                reported_per_cam_px: vec![1.2],
            },
            generalization: None,
            stability: None,
            detection: Some(Detection {
                per_camera: vec![DetectionStat {
                    camera_id: "cam0".to_string(),
                    images_total: 2,
                    images_used: 1,
                    features_detected: 130,
                    features_expected: 260,
                    coverage_pct: 50.0,
                    detect_ms: 7,
                }],
                total_detected: 130,
                total_expected: 260,
            }),
            laser: Some(LaserMetrics {
                per_camera: vec![LaserCamStat {
                    camera_id: "cam0".to_string(),
                    images_total: 2,
                    images_used: 2,
                    points_extracted: 42,
                    extract_ms: 3,
                    plane_residual_m: None,
                    line_residual_px: None,
                    inlier_ratio: None,
                }],
                total_points: 42,
                total_images_used: 2,
                extract_ms: 3,
            }),
            robot_corrections: Some(RobotCorrectionSummary {
                count: 2,
                mean_rot_deg: 0.1,
                max_rot_deg: 0.2,
                mean_trans_mm: 0.4,
                max_trans_mm: 0.8,
                prior_rot_deg: Some(0.5),
                prior_trans_mm: Some(1.0),
                max_rot_prior_ratio: Some(0.4),
                max_trans_prior_ratio: Some(0.8),
                exceeds_prior: false,
            }),
            artifacts: None,
            delta_to_prior: None,
            timing: Timing {
                init_ms: 1,
                optimize_ms: 2,
                total_ms: 10,
                detection_ms: 7,
                stages: None,
            },
            quality: None,
            reproj_report: Some(CompactReprojReport {
                headline_px: 1.2,
                levels: vec![
                    CompactLevelReport {
                        level: ReprojLevel::Intrinsic,
                        overall: level_stats,
                        per_camera: vec![level_stats],
                        per_view: vec![level_stats],
                        residual_count: 3,
                        top_outliers: Vec::new(),
                    },
                    CompactLevelReport {
                        level: ReprojLevel::Handeye,
                        overall: LevelStats {
                            mean: 1.2,
                            ..level_stats
                        },
                        per_camera: vec![level_stats],
                        per_view: vec![level_stats],
                        residual_count: 3,
                        top_outliers: Vec::new(),
                    },
                ],
                gaps: vec![ReprojLevelGap {
                    from: ReprojLevel::Intrinsic,
                    to: ReprojLevel::Handeye,
                    mean_delta_px: 0.2,
                    ratio_to_previous: Some(1.2),
                    ratio_to_intrinsic: Some(1.2),
                }],
            }),
            residual_sidecar: None,
        };

        let md = render_markdown_report(&record);
        assert!(md.contains("# Benchmark Report: ds"));
        assert!(md.contains("## Reprojection Levels"));
        assert!(md.contains("## Level Gaps"));
        assert!(md.contains("## Detection"));
        assert!(md.contains("## Laser Extraction"));
        assert!(md.contains("## Robot Pose Corrections"));
    }
}
