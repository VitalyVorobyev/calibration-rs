//! The study's Markdown report.

use std::collections::BTreeMap;
use std::fmt::Write;

use super::EntryStudy;
use super::eval::{Bin, VariantEval};

fn num(x: Option<f64>, digits: usize) -> String {
    match x {
        Some(v) if v.is_finite() => format!("{v:.digits$}"),
        _ => "–".to_owned(),
    }
}

fn mean(v: impl Iterator<Item = f64>) -> Option<f64> {
    let v: Vec<f64> = v.filter(|x| x.is_finite()).collect();
    (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
}

fn metrics_table(out: &mut String, evals: &[VariantEval]) {
    out.push_str(
        "| localizer | views | corners | det. ms/view | in-sample | σ̂ | held-out pose rms / med | \
         held-out rig | robot-predicted rms / med | epipolar | board length % sq. | pair pose mdeg / ‰ | \
         split σ fx / cx px | split σ k1 | split hand-eye mdeg / ‰ |\n",
    );
    out.push_str("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
    for e in evals {
        let s = &e.split;
        let fx = mean(s.intrinsics.iter().map(|k| k[0]));
        let cx = mean(s.intrinsics.iter().map(|k| k[2]));
        let k1 = mean(s.intrinsics.iter().map(|k| k[4]));
        let he = s
            .handeye
            .map(|h| format!("{} / {}", num(Some(h[0]), 1), num(Some(h[1]), 2)));
        let _ = writeln!(
            out,
            "| {} | {}/{} | {} | {} | {} | {} | {} / {} | {} | {} / {} | {} | {} | {} / {} | {} / {} | {} | {} |",
            e.variant,
            e.views,
            e.total_views,
            e.features,
            (e.detection_ms as f64 / e.total_views.max(1) as f64).round(),
            num(e.in_sample_rms_px, 3),
            num(e.noise_sigma_px, 3),
            num(e.heldout_pose_rms_px, 3),
            num(e.heldout_pose_median_px, 3),
            num(e.heldout_rig_rms_px, 3),
            num(e.heldout_robot_rms_px, 3),
            num(e.heldout_robot_median_px, 3),
            num(e.epipolar_rms_px, 3),
            num(e.board_length_rms_pct, 3),
            num(e.rel_pose_rot_mdeg, 1),
            num(e.rel_pose_trans_milli, 2),
            num(fx, 2),
            num(cx, 2),
            num(k1, 4),
            he.unwrap_or_else(|| "–".to_owned()),
        );
    }
}

fn bins_cell(bins: &[Bin], radial: bool) -> String {
    bins.iter()
        .map(|b| {
            if radial {
                let m = b
                    .mean_radial_px
                    .map_or("–".to_owned(), |m| format!("{m:+.3}"));
                format!("{} ({m})", num(b.rms_px, 3))
            } else {
                num(b.rms_px, 3)
            }
        })
        .collect::<Vec<_>>()
        .join(" · ")
}

fn bins_header(bins: &[Bin]) -> String {
    bins.iter()
        .map(|b| format!("{} (n={})", b.label, b.n))
        .collect::<Vec<_>>()
        .join(" · ")
}

fn structure_table(out: &mut String, evals: &[VariantEval]) {
    let Some(first) = evals.first() else { return };
    let _ = writeln!(
        out,
        "Held-out pose residual RMS px by bin (radial: mean signed outward px in brackets).\n"
    );
    let _ = writeln!(out, "- radial: {}", bins_header(&first.radial_bins));
    let _ = writeln!(out, "- obliquity: {}", bins_header(&first.obliquity_bins));
    let _ = writeln!(out, "- scale: {}", bins_header(&first.scale_bins));
    if first.blur_bins.iter().any(|b| b.n > 0) {
        let _ = writeln!(out, "- blur: {}", bins_header(&first.blur_bins));
    }
    out.push_str("\n| localizer | radial | obliquity | scale | blur |\n|---|---|---|---|---|\n");
    for e in evals {
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {} |",
            e.variant,
            bins_cell(&e.radial_bins, true),
            bins_cell(&e.obliquity_bins, false),
            bins_cell(&e.scale_bins, false),
            bins_cell(&e.blur_bins, false),
        );
    }
    out.push('\n');
}

/// The ratio of each localizer's metric to the first's, per entry.
fn ratios(
    studies: &[&EntryStudy],
    pick: impl Fn(&VariantEval) -> Option<f64>,
    common: bool,
) -> BTreeMap<String, Vec<f64>> {
    let mut out: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for s in studies {
        let evals = if common && !s.common.is_empty() {
            &s.common
        } else {
            &s.own
        };
        let Some(reference) = evals.first().and_then(&pick) else {
            continue;
        };
        for e in evals {
            if let Some(v) = pick(e) {
                out.entry(e.variant.clone())
                    .or_default()
                    .push(v / reference);
            }
        }
    }
    out
}

fn geomean(v: &[f64]) -> Option<f64> {
    let v: Vec<f64> = v
        .iter()
        .copied()
        .filter(|x| x.is_finite() && *x > 0.0)
        .collect();
    (!v.is_empty()).then(|| (v.iter().map(|x| x.ln()).sum::<f64>() / v.len() as f64).exp())
}

fn summary(out: &mut String, studies: &[&EntryStudy], order: &[String]) {
    type Pick = fn(&VariantEval) -> Option<f64>;
    let columns: [(&str, Pick, bool); 9] = [
        ("held-out pose (common)", |e| e.heldout_pose_rms_px, true),
        ("held-out pose (own)", |e| e.heldout_pose_rms_px, false),
        ("robot-predicted (common)", |e| e.heldout_robot_rms_px, true),
        ("held-out rig (common)", |e| e.heldout_rig_rms_px, true),
        ("epipolar (common)", |e| e.epipolar_rms_px, true),
        ("board length (common)", |e| e.board_length_rms_pct, true),
        ("pair pose rot (common)", |e| e.rel_pose_rot_mdeg, true),
        (
            "split σ fx (common)",
            |e| mean(e.split.intrinsics.iter().map(|k| k[0])),
            true,
        ),
        ("corners (own)", |e| Some(e.features as f64), false),
    ];
    let tables: Vec<BTreeMap<String, Vec<f64>>> = columns
        .iter()
        .map(|(_, pick, common)| ratios(studies, pick, *common))
        .collect();
    out.push_str("| localizer |");
    for (name, _, _) in &columns {
        let _ = write!(out, " {name} |");
    }
    out.push_str("\n|---|");
    out.push_str(&"---|".repeat(columns.len()));
    out.push('\n');
    for variant in order {
        let _ = write!(out, "| {variant} |");
        for t in &tables {
            let cell = t.get(variant).map_or("–".to_owned(), |v| {
                format!("{} (n={})", num(geomean(v), 3), v.len())
            });
            let _ = write!(out, " {cell} |");
        }
        out.push('\n');
    }
    out.push('\n');
}

/// The report: per target kind a summary of ratios to the first localizer
/// (geometric mean over entries), then each entry's tables.
pub fn markdown(studies: &[EntryStudy]) -> String {
    let mut out = String::from("# Corner-localizer study\n\n");
    let order: Vec<String> = studies
        .iter()
        .flat_map(|s| s.own.iter().map(|e| e.variant.clone()))
        .fold(Vec::new(), |mut acc, v| {
            if !acc.contains(&v) {
                acc.push(v);
            }
            acc
        });
    let mut kinds: BTreeMap<&str, Vec<&EntryStudy>> = BTreeMap::new();
    for s in studies {
        kinds.entry(s.target.as_str()).or_default().push(s);
    }
    for (kind, list) in &kinds {
        let _ = writeln!(
            out,
            "## {kind}: ratio to `{}`, geometric mean over entries\n",
            order.first().map_or("", String::as_str)
        );
        summary(&mut out, list, &order);
    }
    for s in studies {
        let _ = writeln!(
            out,
            "## {} ({}, {}, {} camera{})\n",
            s.id,
            s.target,
            s.problem,
            s.num_cameras,
            if s.num_cameras == 1 { "" } else { "s" }
        );
        out.push_str("Own features:\n\n");
        metrics_table(&mut out, &s.own);
        if !s.common.is_empty() {
            out.push_str("\nCommon corners:\n\n");
            metrics_table(&mut out, &s.common);
        }
        out.push('\n');
        structure_table(
            &mut out,
            if s.common.is_empty() {
                &s.own
            } else {
                &s.common
            },
        );
        for f in &s.failures {
            let _ = writeln!(out, "- failed: {}: {}", f.variant, f.error);
        }
        out.push('\n');
    }
    out
}
