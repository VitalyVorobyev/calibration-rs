//! The pairing rule (S5): how a reading's images align into views and with
//! the robot poses, checked on every image before it is emitted.
//!
//! `by_index` only over a complete grid (every camera, and every laser
//! stream, has every view) whose images sort into the same view order
//! everywhere, and only when the view token is a single index, a pose file
//! without ids forces it, or the token is not in the file names. A token in
//! the file names is paired by a generated `shared_filename_token` regex.
//! Anything else leaves `pose_pairing` open, with the reason.
//!
//! A pose file's mapped id column pairs views only when its ids are the
//! view tokens: ids that number the rows (`1, 2, 3`) beside a time token in
//! the file names pair by order, as a file without ids does.

use std::collections::BTreeSet;

use super::layout::{Cand, Layout, Reading};
use super::pattern::regex_escape;
use crate::spec::PosePairing;

/// The capture group of the generated pairing regex.
const GROUP: &str = "view";

/// What a pose file tells the pairing rule.
#[derive(Debug, Clone, Copy)]
pub(super) struct PoseFacts<'a> {
    /// Its pose count.
    pub(super) rows: usize,
    /// The pose ids it carries.
    pub(super) ids: PoseIds<'a>,
}

/// The pose ids a pose file carries.
#[derive(Debug, Clone, Copy)]
pub(super) enum PoseIds<'a> {
    /// None: a matrix file, a matrix field, or columns mapped without an
    /// id column.
    None,
    /// Perhaps: a tabular file whose columns are not mapped yet.
    Unmapped,
    /// The values of its mapped id column.
    Values(&'a BTreeSet<String>),
}

/// The pairing a reading gets.
pub(super) enum Pairing {
    /// One camera, no poses, no laser frames: nothing to pair.
    NotNeeded,
    /// A pairing checked on every image, and a note for the person when it
    /// needs one.
    Chosen(PosePairing, Option<String>),
    /// No pairing can be stated from the file names: why.
    Open(String),
}

/// The pairing rule for `reading` (camera ids `ids`), with the pose file's
/// facts when there is one.
pub(super) fn choose(
    layout: &Layout<'_>,
    reading: &Reading,
    ids: &[String],
    poses: Option<PoseFacts<'_>>,
) -> Pairing {
    let cams = &reading.cameras;
    let laser = cams.iter().any(|c| c.laser.is_some());
    if cams.len() == 1 && poses.is_none() && !laser {
        return Pairing::NotNeeded;
    }
    let views = match reading.views() {
        Some(v) => v,
        None => {
            return Pairing::Open(
                "the cameras' file names share no view token, so nothing tells which images \
                 were taken together; by_index would pair them by sort order alone"
                    .to_string(),
            );
        }
    };
    if let Some(p) = poses
        && p.rows != views
    {
        return Pairing::Open(format!(
            "the images make {views} views but the pose file has {} poses",
            p.rows
        ));
    }
    // Every image list the pairing aligns: the targets, then laser frames.
    let lists: Vec<&Cand> = cams
        .iter()
        .flat_map(|c| std::iter::once(&c.target).chain(c.laser.as_ref()))
        .collect();
    let first = lists[0].tokens();
    let first_set: BTreeSet<&str> = first.iter().map(String::as_str).collect();
    let complete = lists.iter().all(|c| {
        c.len() == first.len() && c.tokens().iter().all(|t| first_set.contains(t.as_str()))
    });
    let aligned = complete && lists.iter().all(|c| c.tokens() == first);
    let regex = shared_regex(layout, &lists);
    let index = lists.iter().all(|c| layout.single_view_axis(c));
    // Why the pose rows cannot pair by the view tokens, when they cannot.
    let idless = poses.and_then(|p| match p.ids {
        PoseIds::None => Some("the pose file has no id column to pair views by"),
        PoseIds::Unmapped => None,
        PoseIds::Values(ids) => (!lists
            .iter()
            .all(|c| c.tokens().iter().all(|t| ids.contains(t))))
        .then_some("the pose file's ids are not the file names' view tokens"),
    });

    if aligned {
        return match regex {
            Some(regex) if !index && idless.is_none() => token_pairing(regex, poses),
            _ => Pairing::Chosen(PosePairing::ByIndex, None),
        };
    }
    let why = if complete {
        "the cameras' images sort into different view orders".to_string()
    } else {
        missing_views(reading, ids, views)
    };
    match regex {
        Some(_) if idless.is_some() => Pairing::Open(format!(
            "{why}, and {}; by_index would pair the wrong images",
            idless.unwrap_or_default()
        )),
        Some(regex) => token_pairing(regex, poses),
        None => Pairing::Open(format!(
            "{why}, and the view token is not in the file names (a folder name carries it); \
             by_index would pair the wrong images"
        )),
    }
}

fn token_pairing(regex: String, poses: Option<PoseFacts<'_>>) -> Pairing {
    let note = poses.map(|p| match p.ids {
        PoseIds::Values(_) => {
            "pose_pairing: the pose rows pair with the views by their pose_id column".to_string()
        }
        PoseIds::None | PoseIds::Unmapped => {
            "pose_pairing: the pose rows pair with the views by their pose_id column, which \
             robot_poses.columns has to map"
                .to_string()
        }
    });
    Pairing::Chosen(
        PosePairing::SharedFilenameToken {
            regex,
            group: GROUP.to_string(),
        },
        note,
    )
}

/// Which views each camera lacks, in words.
fn missing_views(reading: &Reading, ids: &[String], views: usize) -> String {
    let lacking: Vec<String> = reading
        .cameras
        .iter()
        .zip(ids)
        .filter_map(|(c, id)| {
            let lacks = views - c.target.len().min(views);
            let laser_lacks = c.laser.as_ref().map_or(0, |l| views - l.len().min(views));
            match (lacks, laser_lacks) {
                (0, 0) => None,
                (n, 0) => Some(format!("{id} lacks {n}")),
                (0, m) => Some(format!("{id}'s laser frames lack {m}")),
                (n, m) => Some(format!("{id} lacks {n} and its laser frames {m}")),
            }
        })
        .collect();
    format!(
        "the cameras do not have every one of the {views} views ({})",
        lacking.join(", ")
    )
}

/// One regex that captures the view token from every image of `lists`, or
/// `None` when their file names do not carry it the same way.
fn shared_regex(layout: &Layout<'_>, lists: &[&Cand]) -> Option<String> {
    let mut bodies = BTreeSet::new();
    let mut exts = BTreeSet::new();
    for cand in lists {
        bodies.insert(layout.token_regex_body(cand)?);
        exts.extend(layout.raw_exts(cand));
    }
    if bodies.len() != 1 {
        return None;
    }
    let body = bodies.into_iter().next()?;
    let exts: Vec<String> = exts.iter().map(|e| regex_escape(e)).collect();
    let ext = match exts.as_slice() {
        [one] => one.clone(),
        many => format!("(?:{})", many.join("|")),
    };
    Some(format!(r"^(?:.*[^0-9])?{body}\.{ext}$"))
}
