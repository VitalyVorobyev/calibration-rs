//! The study's Markdown report.

use std::collections::BTreeMap;
use std::fmt::Write;

use super::EntryStudy;
use super::eval::VariantEval;
use super::stats::{Bin, ClusteredMean};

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
        "| localizer | views | corners | det. ms/view | in-sample | σ̂ | refit rms / med | \
         rig refit | robot-predicted rms / med | epipolar | board length % sq. | pair pose mdeg / ‰ | \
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
            num(e.refit_rms_px, 3),
            num(e.refit_median_px, 3),
            num(e.rig_refit_rms_px, 3),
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
        "Held-out refit residual RMS px by bin (radial: mean signed outward px in brackets).\n"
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

/// The evaluations a summary column reads: the common corners or each
/// localizer's own.
fn evals(s: &EntryStudy, common: bool) -> &[VariantEval] {
    if common && !s.common.is_empty() {
        &s.common
    } else {
        &s.own
    }
}

fn split_fx(e: &VariantEval) -> Option<f64> {
    mean(e.split.intrinsics.iter().map(|k| k[0]))
}

fn split_cx(e: &VariantEval) -> Option<f64> {
    mean(e.split.intrinsics.iter().map(|k| k[2]))
}

type Pick = fn(&VariantEval) -> Option<f64>;

/// A summary cell: the geometric mean of the ratios, with the number of
/// entries when it is not all of them.
fn ratio_cell(t: &BTreeMap<String, Vec<f64>>, variant: &str, entries: usize) -> String {
    match t.get(variant) {
        Some(v) if !v.is_empty() => {
            let g = num(geomean(v), 2);
            if v.len() == entries {
                g
            } else {
                format!("{g} (n={})", v.len())
            }
        }
        _ => "–".to_owned(),
    }
}

fn summary(out: &mut String, studies: &[&EntryStudy], order: &[String]) {
    // (header, metric, on the common corners, with the own-features value
    // in brackets)
    let columns: [(&str, Pick, bool, bool); 7] = [
        ("refit", |e| e.refit_rms_px, true, true),
        ("rig refit", |e| e.rig_refit_rms_px, true, false),
        ("epipolar RMS", |e| e.epipolar_rms_px, true, false),
        ("board length RMS", |e| e.board_length_rms_pct, true, true),
        ("robot-predicted", |e| e.heldout_robot_rms_px, true, false),
        ("split σ fx", split_fx, true, false),
        ("corners", |e| Some(e.features as f64), false, false),
    ];
    let n = studies.len();
    out.push_str("| localizer |");
    for (name, ..) in &columns {
        let _ = write!(out, " {name} |");
    }
    out.push_str("\n|---|");
    out.push_str(&"---|".repeat(columns.len()));
    out.push('\n');
    for variant in order {
        let _ = write!(out, "| {variant} |");
        for (_, pick, common, bracket) in &columns {
            let cell = ratio_cell(&ratios(studies, pick, *common), variant, n);
            let own = ratio_cell(&ratios(studies, pick, false), variant, n);
            if *bracket && own != "–" {
                let _ = write!(out, " {cell} [{own}] |");
            } else {
                let _ = write!(out, " {cell} |");
            }
        }
        out.push('\n');
    }
    out.push('\n');
}

fn interval(r: Option<&super::paired::PairedRatio>) -> (String, String) {
    match r {
        Some(r) => {
            let lo = r.fold_ratios.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = r
                .fold_ratios
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            (
                format!("{:.3} [{:.3}, {:.3}]", r.ratio, r.ci[0], r.ci[1]),
                format!(
                    "{}/{} ({:.3}–{:.3}); views {}/{}",
                    r.folds_lower,
                    r.fold_ratios.len(),
                    lo,
                    hi,
                    r.views_lower,
                    r.views
                ),
            )
        }
        None => ("–".to_owned(), "–".to_owned()),
    }
}

fn paired_table(out: &mut String, studies: &[EntryStudy]) {
    out.push_str(
        "| dataset | localizer | corners | refit | lower in folds (range); views | \
         robot-predicted | lower in folds (range); views |\n|---|---|---|---|---|---|---|\n",
    );
    for s in studies {
        for p in &s.paired {
            let (refit, refit_folds) = interval(p.refit.as_ref());
            let (robot, robot_folds) = interval(p.robot.as_ref());
            let _ = writeln!(
                out,
                "| {} | {} | {} | {refit} | {refit_folds} | {robot} | {robot_folds} |",
                s.id, p.variant, p.corners
            );
        }
    }
    out.push('\n');
}

fn mean_cell(m: Option<ClusteredMean>, digits: usize) -> String {
    match m {
        Some(m) => format!("{:+.digits$} ± {:.digits$}", m.mean, m.se),
        None => "–".to_owned(),
    }
}

fn bias_table(out: &mut String, studies: &[EntryStudy]) {
    out.push_str(
        "| dataset | localizer | pixel lock (own) | ½-px lock | within 0.1 px | epipolar mean px | \
         board length mean % | split σ fx | split σ cx | split σ cy | split hand-eye mdeg / ‰ |\n\
         |---|---|---|---|---|---|---|---|---|---|---|\n",
    );
    for s in studies {
        let common = evals(s, true);
        for e in &s.own {
            let c = common.iter().find(|c| c.variant == e.variant).unwrap_or(e);
            let lock = e.pixel_lock.map_or("–".to_owned(), |l| {
                format!("{:+.3} ± {:.3}", l.mean_cos, l.se)
            });
            let half = e
                .pixel_lock
                .and_then(|l| Some(format!("{:+.3} ± {:.3}", l.mean_cos_half?, l.se_half?)))
                .unwrap_or_else(|| "–".to_owned());
            let near = num(e.pixel_lock.and_then(|l| l.near_integer), 3);
            let he = c
                .split
                .handeye
                .map_or("–".to_owned(), |h| format!("{:.1} / {:.2}", h[0], h[1]));
            let _ = writeln!(
                out,
                "| {} | {} | {lock} | {half} | {near} | {} | {} | {} | {} | {} | {he} |",
                s.id,
                e.variant,
                mean_cell(c.epipolar_mean_px, 3),
                mean_cell(c.board_length_mean_pct, 3),
                num(split_fx(c), 2),
                num(split_cx(c), 2),
                num(mean(c.split.intrinsics.iter().map(|k| k[3])), 2),
            );
        }
    }
    out.push('\n');
}

/// Each localizer's refit and robot-predicted residual against the
/// reference's, beside the entry's median square size and blur.
fn scale_table(out: &mut String, studies: &[&EntryStudy], order: &[String]) {
    let _ = write!(out, "| dataset | square px | blur σ px |");
    for v in order.iter().skip(1) {
        let _ = write!(out, " {v} refit / robot |");
    }
    let _ = writeln!(
        out,
        "\n|---|---|---|{}",
        "---|".repeat(order.len().saturating_sub(1))
    );
    for s in studies {
        let ev = evals(s, true);
        let Some(reference) = ev.first() else {
            continue;
        };
        let _ = write!(
            out,
            "| {} | {} | {} |",
            s.id,
            num(reference.square_px_median, 1),
            num(reference.blur_px_median, 2)
        );
        for v in order.iter().skip(1) {
            let cell = ev
                .iter()
                .find(|e| e.variant == *v)
                .map_or("–".to_owned(), |e| {
                    let r = |a: Option<f64>, b: Option<f64>| match (a, b) {
                        (Some(a), Some(b)) => format!("{:.3}", a / b),
                        _ => "–".to_owned(),
                    };
                    format!(
                        "{} / {}",
                        r(e.refit_rms_px, reference.refit_rms_px),
                        r(e.heldout_robot_rms_px, reference.heldout_robot_rms_px)
                    )
                });
            let _ = write!(out, " {cell} |");
        }
        out.push('\n');
    }
    out.push('\n');
}

fn per_dataset(out: &mut String, studies: &[&EntryStudy], order: &[String]) {
    out.push_str(
        "| dataset | localizer | views | corners own / common | refit own / common | rig refit | \
         robot-predicted | epipolar RMS | board length RMS % | split σ fx |\n\
         |---|---|---|---|---|---|---|---|---|---|\n",
    );
    for s in studies {
        let common = evals(s, true);
        for variant in order {
            let Some(o) = s.own.iter().find(|e| e.variant == *variant) else {
                if s.failures
                    .iter()
                    .any(|f| f.variant.starts_with(variant.as_str()))
                {
                    let _ = writeln!(out, "| {} | {variant} | no board | | | | | | | |", s.id);
                }
                continue;
            };
            let c = common.iter().find(|e| e.variant == *variant).unwrap_or(o);
            let _ = writeln!(
                out,
                "| {} | {variant} | {}/{} | {} / {} | {} / {} | {} | {} | {} | {} | {} |",
                s.id,
                o.views,
                o.total_views,
                o.features,
                c.features,
                num(o.refit_rms_px, 3),
                num(c.refit_rms_px, 3),
                num(c.rig_refit_rms_px, 3),
                num(o.heldout_robot_rms_px, 3),
                num(c.epipolar_rms_px, 3),
                num(c.board_length_rms_pct, 2),
                num(split_fx(c), 2),
            );
        }
    }
    out.push('\n');
}

/// The localizers in the order they first appear.
fn variant_order(studies: &[EntryStudy]) -> Vec<String> {
    studies
        .iter()
        .flat_map(|s| s.own.iter().map(|e| e.variant.clone()))
        .fold(Vec::new(), |mut acc, v| {
            if !acc.contains(&v) {
                acc.push(v);
            }
            acc
        })
}

/// The report, the tables of the study's note first: per target kind a
/// summary of ratios to the first localizer (geometric mean over entries),
/// the paired fold-level comparisons, the bias-sensitive measures, a table
/// per target kind; then each entry's full tables.
pub fn markdown(studies: &[EntryStudy]) -> String {
    let mut out = String::from("# Corner-localizer study\n\n");
    let order = variant_order(studies);
    let reference = order.first().map_or("", String::as_str);
    let mut kinds: BTreeMap<&str, Vec<&EntryStudy>> = BTreeMap::new();
    for s in studies {
        kinds.entry(s.target.as_str()).or_default().push(s);
    }
    let _ = writeln!(
        out,
        "## Summary: ratio to `{reference}`, geometric mean over entries\n\n\
         On the common corners, each localizer's own in brackets; corners on its own. \
         Refit, rig refit, epipolar and board length RMS measure noise and consistency, \
         not accuracy.\n"
    );
    for (kind, list) in &kinds {
        let ids: Vec<&str> = list.iter().map(|s| s.id.as_str()).collect();
        let _ = writeln!(out, "### {kind} ({})\n", ids.join(", "));
        summary(&mut out, list, &order);
    }
    let _ = writeln!(
        out,
        "## Paired against `{reference}`, folds resampled\n\n\
         Ratio of the pooled RMS over the same held-out views, 95 % interval from {} \
         draws of whole folds, the folds and views where the localizer is lower.\n",
        super::paired::DRAWS
    );
    paired_table(&mut out, studies);
    out.push_str(
        "## Bias-sensitive measures\n\n\
         Pixel lock: mean cos(2π·frac) of the corner coordinates (0 unlocked, > 0 toward \
         integers), ± its standard error. Epipolar and board-length means: signed, ± a \
         standard error clustered by view, on the common corners.\n\n",
    );
    bias_table(&mut out, studies);
    for (kind, list) in &kinds {
        let _ = writeln!(out, "## Per dataset: {kind}\n");
        per_dataset(&mut out, list, &order);
        let _ = writeln!(
            out,
            "Against image scale and blur (medians over the held-out corners; ratios to \
             `{reference}`, common corners):\n"
        );
        scale_table(&mut out, list, &order);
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
        structure_table(&mut out, evals(s, true));
        for f in &s.failures {
            let _ = writeln!(out, "- failed: {}: {}", f.variant, f.error);
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::localizer::eval::ViewScore;
    use crate::localizer::lock::PixelLock;
    use crate::localizer::paired::paired;

    fn eval(variant: &str, refit: f64, robot: f64) -> VariantEval {
        VariantEval {
            variant: variant.to_owned(),
            views: 10,
            total_views: 10,
            features: 1000,
            refit_rms_px: Some(refit),
            heldout_robot_rms_px: Some(robot),
            pixel_lock: Some(PixelLock {
                mean_cos: if variant == "chess" { 0.08 } else { 0.01 },
                se: 0.004,
                n: 2000,
                mean_cos_half: Some(0.03),
                se_half: Some(0.004),
                near_integer: Some(0.25),
            }),
            board_length_mean_pct: Some(ClusteredMean {
                mean: -0.12,
                se: 0.03,
                n: 400,
                views: 10,
            }),
            per_view: (0..10)
                .map(|k| ViewScore {
                    key: k,
                    fold: k % 5,
                    refit_ssr: refit * refit * 100.0,
                    refit_n: 100,
                    robot_ssr: robot * robot * 100.0,
                    robot_n: 100,
                })
                .collect(),
            ..VariantEval::default()
        }
    }

    #[test]
    fn the_report_carries_the_notes_tables() {
        let (chess, saddle) = (eval("chess", 0.2, 2.0), eval("saddle:r2", 0.1, 2.1));
        let study = EntryStudy {
            id: "board".to_owned(),
            target: "chessboard".to_owned(),
            problem: "SingleCamHandeye".to_owned(),
            num_cameras: 1,
            paired: vec![paired(&chess, &saddle, "own", 1)],
            own: vec![chess, saddle],
            common: Vec::new(),
            failures: Vec::new(),
        };
        let md = markdown(&[study]);
        for needle in [
            "## Summary: ratio to `chess`",
            "### chessboard (board)",
            // Refit ratio 0.5 on the common corners (the own ones here),
            // robot 1.05.
            "| saddle:r2 | 0.50 [0.50] | – | – | – | 1.05 |",
            "| board | saddle:r2 | own | 0.500 [0.500, 0.500] | 5/5 (0.500–0.500); views 10/10 |",
            "1.050 [1.050, 1.050] | 0/5 (1.050–1.050); views 0/10 |",
            "| board | chess | +0.080 ± 0.004 | +0.030 ± 0.004 | 0.250 | – | -0.120 ± 0.030 |",
            "## Per dataset: chessboard",
            "| board | saddle:r2 | 10/10 | 1000 / 1000 | 0.100 / 0.100 |",
        ] {
            assert!(md.contains(needle), "missing `{needle}` in\n{md}");
        }
    }
}
