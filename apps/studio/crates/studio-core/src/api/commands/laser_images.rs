//! Where a camera's laser frames are, looked for by where its target frames
//! are: the same name with the target's word replaced (`target_*.png` →
//! `laser_*.png`), or the same name in a laser folder beside
//! (`cam0/*.png` → `cam0/laser/*.png`). A candidate counts only when it
//! matches files that no camera uses as target images, and the user is
//! shown what it is and how many it matches before anything is written.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use vision_calibration::dataset::{CameraSource, DatasetSpec, ImagePattern, ProblemKind};
use vision_calibration::dataset_runner::input_files;

use crate::api::{Ctx, StudioError};
use crate::runs::slash;

/// What was found for one camera.
pub struct Found {
    /// The files its target images are.
    pub target_frames: usize,
    /// Its laser images and how many there are; `None` when no candidate
    /// matches.
    pub laser: Option<(ImagePattern, usize)>,
}

/// The laser images of each camera of `dataset`, whose relative paths
/// resolve against `data_root`. Images are listed, none is read.
pub fn find(ctx: &Ctx, dataset: &DatasetSpec, data_root: &Path) -> Result<Vec<Found>, StudioError> {
    let list = |source: &ImagePattern| files(ctx, dataset, source, data_root);
    let targets = dataset
        .cameras
        .iter()
        .map(|camera| list(&camera.images))
        .collect::<Result<Vec<_>, _>>()?;
    let taken: BTreeSet<&PathBuf> = targets.iter().flatten().collect();
    let lasers: Vec<_> = dataset
        .cameras
        .iter()
        .map(|camera| {
            rules().into_iter().find_map(|rule| {
                let source = rule.apply_to(&camera.images, data_root)?;
                // A candidate outside the roots, or one that is no pattern,
                // is no candidate.
                let files = list(&source).ok()?;
                (!files.is_empty() && files.iter().all(|f| !taken.contains(f)))
                    .then_some((source, files))
            })
        })
        .collect();
    // Two cameras with images of their own do not share laser images: a
    // laser folder without a camera in its name says nothing about whose
    // they are. (The cameras of one tiled image share both.)
    let shared = |i: usize| {
        lasers.iter().enumerate().any(|(j, other)| {
            let (Some((_, mine)), Some((_, theirs))) = (&lasers[i], other) else {
                return false;
            };
            targets[i] != targets[j] && !mine.is_disjoint(theirs)
        })
    };
    let shared: Vec<bool> = (0..lasers.len()).map(shared).collect();
    Ok(targets
        .iter()
        .zip(lasers)
        .zip(shared)
        .map(|((target, laser), shared)| Found {
            target_frames: target.len(),
            laser: laser
                .filter(|_| !shared)
                .map(|(source, files)| (source, files.len())),
        })
        .collect())
}

/// The files `source` names, as a run lists a camera's images, each checked
/// to lie inside a root.
fn files(
    ctx: &Ctx,
    dataset: &DatasetSpec,
    source: &ImagePattern,
    data_root: &Path,
) -> Result<BTreeSet<PathBuf>, StudioError> {
    let camera = CameraSource::new("camera", source.clone());
    let one = DatasetSpec::new(
        vec![camera],
        dataset.target.clone(),
        ProblemKind::PlanarIntrinsics,
    );
    ctx.scope.check_dataset(&one, data_root)?;
    Ok(input_files(&one, data_root)?
        .into_iter()
        .filter(|file| file.is_file())
        .collect())
}

/// What target images are called where the laser images beside them are
/// called `laser`; a word also counts as part of a longer one (`targets` →
/// `lasers`).
const WORDS: [&str; 7] = [
    "target",
    "targets",
    "chessboard",
    "charuco",
    "ringgrid",
    "board",
    "pattern",
];

const LASER: &str = "laser";

/// The parts of a path a word is replaced in.
#[derive(Debug, Clone, Copy)]
enum Parts {
    All,
    Name,
    Folders,
}

/// A laser folder in place of, or added to, a path's folders. `up` counts
/// from the file: 0 is the folder it lies in.
#[derive(Debug, Clone, Copy)]
enum Folder {
    /// `laser/` added with `up` folders after it.
    Added { up: usize },
    /// The folder `up` replaced by `laser/`.
    Replaced { up: usize },
    /// The folder `up` with `laser` in its name: `cam0_laser`, `cam0-laser`,
    /// `laser_cam0`.
    Named {
        up: usize,
        before: &'static str,
        after: &'static str,
    },
}

/// One way to name laser images after target images.
#[derive(Debug, Clone, Copy)]
struct Rule {
    word: Option<(&'static str, Parts)>,
    folder: Option<Folder>,
}

/// How many folders above the images a laser folder is looked for.
const LEVELS: usize = 3;

/// The rules, the most literal first.
fn rules() -> Vec<Rule> {
    let words = |parts: Parts| WORDS.into_iter().map(move |word| (word, parts));
    let mut rules: Vec<Rule> = [Parts::All, Parts::Name, Parts::Folders]
        .into_iter()
        .flat_map(words)
        .map(|word| Rule {
            word: Some(word),
            folder: None,
        })
        .collect();
    let folders = (0..LEVELS).flat_map(|up| {
        let named = |before, after| Folder::Named { up, before, after };
        [
            Folder::Added { up },
            named("", "_laser"),
            named("", "-laser"),
            named("laser_", ""),
            Folder::Replaced { up },
        ]
    });
    for folder in folders {
        let names = words(Parts::Name).map(Some).chain([None]);
        rules.extend(names.map(|word| Rule {
            word,
            folder: Some(folder),
        }));
    }
    rules
}

impl Rule {
    /// The source this rule makes of `source`; of a list, the paths that
    /// are files. `None` when it does not apply.
    fn apply_to(&self, source: &ImagePattern, data_root: &Path) -> Option<ImagePattern> {
        match source {
            ImagePattern::Glob { pattern } => Some(ImagePattern::Glob {
                pattern: self.apply(&pattern.replace('\\', "/"))?,
            }),
            ImagePattern::List { paths } => {
                let paths: Vec<PathBuf> = paths
                    .iter()
                    .filter_map(|path| self.apply(&slash(path)))
                    .map(PathBuf::from)
                    .filter(|path| data_root.join(path).is_file())
                    .collect();
                (!paths.is_empty()).then_some(ImagePattern::List { paths })
            }
            _ => None,
        }
    }

    /// The path this rule makes of the `/`-separated `path`.
    fn apply(&self, path: &str) -> Option<String> {
        let mut parts: Vec<String> = path.split('/').map(str::to_owned).collect();
        let name = parts.len() - 1;
        if let Some((word, within)) = self.word {
            let within = match within {
                Parts::All => 0..name + 1,
                Parts::Name => name..name + 1,
                Parts::Folders => 0..name,
            };
            let before = parts.clone();
            for part in &mut parts[within] {
                *part = replaced(part, word);
            }
            if parts == before {
                return None;
            }
        }
        match self.folder {
            None => {}
            Some(Folder::Added { up }) => parts.insert(name.checked_sub(up)?, LASER.into()),
            Some(Folder::Replaced { up }) => {
                parts[name.checked_sub(up + 1)?] = LASER.into();
            }
            Some(Folder::Named { up, before, after }) => {
                let folder = &mut parts[name.checked_sub(up + 1)?];
                *folder = format!("{before}{folder}{after}");
            }
        }
        Some(parts.join("/"))
    }
}

/// `text` with every `word`, in any case, as `laser` in the case it was in:
/// all capitals, a capital first, else small letters.
fn replaced(text: &str, word: &str) -> String {
    let lower = text.to_ascii_lowercase();
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    for (start, found) in lower.match_indices(word) {
        out.push_str(&text[at..start]);
        at = start + found.len();
        let was = &text[start..at];
        if was.chars().all(|c| c.is_ascii_uppercase()) {
            out.push_str(&LASER.to_ascii_uppercase());
        } else if was.starts_with(|c: char| c.is_ascii_uppercase()) {
            out.push_str("Laser");
        } else {
            out.push_str(LASER);
        }
    }
    out.push_str(&text[at..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidates(path: &str) -> Vec<String> {
        rules().iter().filter_map(|rule| rule.apply(path)).collect()
    }

    #[test]
    fn a_word_for_the_target_becomes_laser_in_its_own_case() {
        assert_eq!(replaced("target_*.png", "target"), "laser_*.png");
        assert_eq!(replaced("Target_*.png", "target"), "Laser_*.png");
        assert_eq!(replaced("TARGET.BMP", "target"), "LASER.BMP");
        assert_eq!(candidates("cam0/target_*.png")[0], "cam0/laser_*.png");
        let folders = candidates("targets/cam0/target_*.png");
        for path in [
            "lasers/cam0/laser_*.png",
            "laser/cam0/target_*.png",
            "targets/cam0/laser_*.png",
        ] {
            assert!(folders.iter().any(|c| c == path), "{path}: {folders:?}");
        }
    }

    #[test]
    fn a_laser_folder_is_looked_for_beside_the_images() {
        let found = candidates("cam0/images/*.png");
        for path in [
            "cam0/images/laser/*.png",
            "cam0/laser/images/*.png",
            "laser/cam0/images/*.png",
            "cam0/laser/*.png",
            "cam0_laser/images/*.png",
        ] {
            assert!(found.iter().any(|c| c == path), "{path}: {found:?}");
        }
        // No folder of the path is made up above its first.
        assert_eq!(candidates("*.png"), ["laser/*.png"]);
    }
}
