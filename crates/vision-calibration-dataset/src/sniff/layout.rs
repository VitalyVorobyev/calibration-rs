//! Reading a folder's layout from its file names; no image is read.
//!
//! - **Skeletons.** Each image path (relative, `/`-separated, extension
//!   dropped) is split into literal text and numbers ("fields"): a run of
//!   ASCII digits with an optional sign and decimal fraction
//!   (`[+-]?[0-9]+(\.[0-9]+)?`, a `+` or `-` right after a digit being a
//!   separator). Its skeleton keeps the text and marks each field. A field
//!   with one value over a stream is literal text, and a sign that every
//!   value of a field carries is written as literal text in globs and
//!   regexes (`img-003` stays `img-[0-9]*`).
//! - **View tokens by value.** A view token is its fields read by value
//!   (`00003`, `3` and `+3` are one view), unless that would give one
//!   camera two images of one view.
//! - **Streams.** Images of one skeleton and extension form a stream, so
//!   literal text that differs (`target_#` beside `laser_#`) makes different
//!   streams. Images that fit no stream of two or more are left out (with a
//!   note) when their folder holds a stream, and read as one stream of their
//!   own otherwise.
//! - **The camera field of a stream.** Fields whose values are in one-to-one
//!   correspondence over the stream (a folder `cam1/` holding `cam1_*.png`)
//!   are one axis. With an axis read as the cameras, the view token of an
//!   image is the other axes' values, leaving out an axis that is a function
//!   of the camera axis (it describes a camera, not a view); likewise the
//!   transposed reading leaves out a date that a time of day determines. An
//!   axis is a camera candidate when it has at least two values, at most as
//!   many as there are view tokens, and at least two images per value.
//!   - On a full grid (every view token under two of its values at least)
//!     the axis with the fewest values is read confidently, unless another
//!     axis is a full grid too or the transposed grid is about as plausible
//!     (the axis has at least half as many values as there are view
//!     tokens): then each is a reading.
//!   - On a partial grid (some tokens shared) the axis is read confidently
//!     only when it names folders (one camera per folder); otherwise the
//!     single-camera reading is offered after it.
//!   - An axis whose values share no view token (cameras that stamp their
//!     own times, or one camera over two days) is read confidently only when
//!     it names folders; otherwise the single-camera reading comes first and
//!     the axis after it.
//! - **Streams to cameras.** Streams whose images share a folder and a view
//!   token are frames of one camera (a target and a laser stream) or
//!   cameras of their own; both readings are offered, never one silently. A
//!   name containing `laser` only orders them.
//! - **The pose-count veto.** A pose file of `M` poses drops every reading
//!   that cannot pair with `M` poses (applied by the caller through
//!   [`Reading::fits_poses`]).

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use super::pattern::{Glob, by_value, natural_cmp, number_end, regex_escape};
use crate::spec::ImagePattern;

/// One image file under the sniff root.
pub(super) struct ImageFile {
    /// Path relative to the root, `/`-separated, with its extension.
    pub(super) rel: String,
    /// The extension as on disk.
    pub(super) raw_ext: String,
    /// The extension in lower case: images of one stream share it.
    pub(super) ext: String,
}

impl ImageFile {
    pub(super) fn new(rel: String, raw_ext: String) -> Self {
        let ext = raw_ext.to_ascii_lowercase();
        Self { rel, raw_ext, ext }
    }

    /// The path without its extension.
    fn stem_path(&self) -> &str {
        &self.rel[..self.rel.len() - self.raw_ext.len() - 1]
    }

    /// The folder, relative to the root (`""` for the root itself).
    pub(super) fn dir(&self) -> &str {
        self.rel.rfind('/').map_or("", |i| &self.rel[..i])
    }

    /// The file name without its extension.
    fn file_stem(&self) -> &str {
        let stem = self.stem_path();
        stem.rfind('/').map_or(stem, |i| &stem[i + 1..])
    }
}

/// One piece of a skeleton.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Slot {
    /// Literal text (no number).
    Lit(String),
    /// A number: `[+-]?[0-9]+(\.[0-9]+)?`.
    Field,
}

/// `text` as a skeleton and the text of each of its fields.
fn split(text: &str) -> (Vec<Slot>, Vec<String>) {
    let chars: Vec<char> = text.chars().collect();
    let mut slots = Vec::new();
    let mut values = Vec::new();
    let mut lit = String::new();
    let mut i = 0;
    while i < chars.len() {
        match number_end(&chars, i) {
            Some(end) => {
                if !lit.is_empty() {
                    slots.push(Slot::Lit(std::mem::take(&mut lit)));
                }
                slots.push(Slot::Field);
                values.push(chars[i..end].iter().collect());
                i = end;
            }
            None => {
                lit.push(chars[i]);
                i += 1;
            }
        }
    }
    if !lit.is_empty() {
        slots.push(Slot::Lit(lit));
    }
    (slots, values)
}

/// What a field's values look like over a stream: what its glob and its
/// regex have to match.
#[derive(Debug, Clone, Copy, Default)]
struct Shape {
    /// The sign every value carries: literal text before the field.
    sign: Option<char>,
    /// Some values carry a sign and others another or none.
    signed: bool,
    /// Some value has a decimal fraction.
    decimal: bool,
}

impl Shape {
    fn of(values: &[String]) -> Self {
        let sign_of = |v: &String| v.chars().next().filter(|c| matches!(c, '+' | '-'));
        let first = values.first().and_then(sign_of);
        let constant = values.iter().all(|v| sign_of(v) == first);
        Self {
            sign: first.filter(|_| constant),
            signed: !constant,
            decimal: values.iter().any(|v| v.contains('.')),
        }
    }

    /// `value` without the sign every value carries.
    fn strip<'v>(&self, value: &'v str) -> &'v str {
        match self.sign {
            Some(sign) => value.strip_prefix(sign).unwrap_or(value),
            None => value,
        }
    }

    /// The regex of a value without its constant sign.
    fn regex(&self) -> String {
        let mut out = String::new();
        if self.signed {
            out.push_str("[+-]?");
        }
        out.push_str("[0-9]+");
        if self.decimal {
            out.push_str(r"(?:\.[0-9]+)?");
        }
        out
    }
}

/// Fields whose values correspond one to one: one axis of a stream.
struct Dim {
    /// Field indices, the first one leading.
    fields: Vec<usize>,
    /// Whether the axis names folders: one of its fields lies in a folder
    /// name that no other axis varies (`cam1/`, not `20250101_120000/`).
    folder: bool,
}

/// Images of one skeleton and extension (S2).
pub(super) struct Stream {
    /// The skeleton; empty for an unstructured stream.
    slots: Vec<Slot>,
    /// Image indices, in natural order of their paths.
    files: Vec<usize>,
    /// `values[field][position]`: each field's text per image.
    values: Vec<Vec<String>>,
    /// What each field's values look like.
    shapes: Vec<Shape>,
    /// Whether each field lies in a folder name (rather than the file name).
    field_in_dir: Vec<bool>,
    /// The varying axes.
    dims: Vec<Dim>,
    /// `depends[e][d]`: axis `e`'s value is a function of axis `d`'s (a
    /// date field beside a time of day). Such an axis is an attribute of
    /// `d`'s values, not a coordinate of its own, when `d` is read as the
    /// cameras.
    depends: Vec<Vec<bool>>,
    /// Images that fit no stream of two or more, read as one stream of
    /// their folder; its view tokens are the file names.
    unstructured: bool,
    /// Literal text of the file name (fields left out), trimmed: the
    /// stream's name.
    name: String,
}

impl Stream {
    fn structured(slots: Vec<Slot>, mut files: Vec<usize>, images: &[ImageFile]) -> Self {
        files.sort_by(|&a, &b| natural_cmp(&images[a].rel, &images[b].rel));
        let n_fields = slots.iter().filter(|s| **s == Slot::Field).count();
        let mut values = vec![Vec::with_capacity(files.len()); n_fields];
        for &i in &files {
            let (_, vals) = split(images[i].stem_path());
            for (f, v) in vals.into_iter().enumerate() {
                values[f].push(v);
            }
        }
        // A field lies in a folder name when a `/` follows it; `component`
        // is the index of its path component.
        let mut field_in_dir = Vec::with_capacity(n_fields);
        let mut component = Vec::with_capacity(n_fields);
        let mut separators = 0;
        for (k, slot) in slots.iter().enumerate() {
            match slot {
                Slot::Field => {
                    let later_sep = slots[k + 1..]
                        .iter()
                        .any(|s| matches!(s, Slot::Lit(t) if t.contains('/')));
                    field_in_dir.push(later_sep);
                    component.push(separators);
                }
                Slot::Lit(t) => separators += t.matches('/').count(),
            }
        }
        let varying: Vec<usize> = (0..n_fields)
            .filter(|&f| values[f].iter().any(|v| *v != values[f][0]))
            .collect();
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut assigned = vec![false; n_fields];
        for (k, &f) in varying.iter().enumerate() {
            if assigned[f] {
                continue;
            }
            let mut fields = vec![f];
            for &g in &varying[k + 1..] {
                if !assigned[g] && one_to_one(&values[f], &values[g]) {
                    assigned[g] = true;
                    fields.push(g);
                }
            }
            groups.push(fields);
        }
        let dim_of_field = |f: usize| groups.iter().position(|g| g.contains(&f));
        let dims: Vec<Dim> = groups
            .iter()
            .enumerate()
            .map(|(d, fields)| {
                let folder = fields.iter().any(|&f| {
                    field_in_dir[f]
                        && varying
                            .iter()
                            .filter(|&&g| component[g] == component[f])
                            .all(|&g| dim_of_field(g) == Some(d))
                });
                Dim {
                    fields: fields.clone(),
                    folder,
                }
            })
            .collect();
        let depends = (0..dims.len())
            .map(|e| {
                (0..dims.len())
                    .map(|d| {
                        e != d
                            && function_of(&values[dims[e].fields[0]], &values[dims[d].fields[0]])
                    })
                    .collect()
            })
            .collect();
        let name_start = slots
            .iter()
            .rposition(|s| matches!(s, Slot::Lit(t) if t.contains('/')));
        let mut name = String::new();
        for (k, slot) in slots.iter().enumerate() {
            if let Slot::Lit(t) = slot {
                match name_start {
                    Some(start) if k < start => {}
                    Some(start) if k == start => {
                        name.push_str(t.rsplit('/').next().unwrap_or(""));
                    }
                    _ => name.push_str(t),
                }
            }
        }
        let name = trim_name(&name);
        let shapes = values.iter().map(|v| Shape::of(v)).collect();
        Self {
            slots,
            files,
            values,
            shapes,
            field_in_dir,
            dims,
            depends,
            unstructured: false,
            name,
        }
    }

    fn unstructured(mut files: Vec<usize>, images: &[ImageFile]) -> Self {
        files.sort_by(|&a, &b| natural_cmp(&images[a].rel, &images[b].rel));
        let dir = images[files[0]].dir();
        let name = trim_name(dir.rsplit('/').next().unwrap_or(""));
        Self {
            slots: Vec::new(),
            files,
            values: Vec::new(),
            shapes: Vec::new(),
            field_in_dir: Vec::new(),
            dims: Vec::new(),
            depends: Vec::new(),
            unstructured: true,
            name,
        }
    }

    fn leader(&self, dim: usize) -> &[String] {
        &self.values[self.dims[dim].fields[0]]
    }

    /// The axes that make the view token when `camera` is the camera axis:
    /// every other axis that is not a function of it.
    fn view_dims(&self, camera: Option<usize>) -> Vec<usize> {
        (0..self.dims.len())
            .filter(|&e| match camera {
                Some(d) => e != d && !self.depends[e][d],
                None => true,
            })
            .collect()
    }

    /// The view token of the image at `pos` when `camera` is the camera
    /// axis: the view axes' values, read by value.
    fn token(&self, pos: usize, camera: Option<usize>, images: &[ImageFile]) -> String {
        if self.unstructured {
            return images[self.files[pos]].file_stem().to_string();
        }
        let parts: Vec<String> = self
            .view_dims(camera)
            .into_iter()
            .map(|e| by_value(&self.leader(e)[pos]))
            .collect();
        parts.join("_")
    }

    /// The view token of the image at `pos` as written: the view axes'
    /// text, without a sign every value carries (what a pairing regex
    /// captures and a pose id is compared with).
    fn text_token(&self, pos: usize, camera: Option<usize>, images: &[ImageFile]) -> String {
        if self.unstructured {
            return images[self.files[pos]].file_stem().to_string();
        }
        let parts: Vec<&str> = self
            .view_dims(camera)
            .into_iter()
            .map(|e| {
                let field = self.dims[e].fields[0];
                self.shapes[field].strip(&self.values[field][pos])
            })
            .collect();
        parts.join("_")
    }

    /// The camera axes this stream can be read with, the draft's first
    /// (S3); `None` is the single-camera reading.
    fn options(&self) -> Vec<Option<usize>> {
        if self.dims.len() < 2 {
            return vec![None];
        }
        #[derive(PartialEq)]
        enum Fit {
            Full,
            Partial,
            Disjoint,
        }
        struct Axis {
            dim: usize,
            values: usize,
            tokens: usize,
            fit: Fit,
        }
        let mut axes = Vec::new();
        for d in 0..self.dims.len() {
            let leader = self.leader(d);
            let mut per_value: BTreeMap<&str, usize> = BTreeMap::new();
            let mut per_token: BTreeMap<String, BTreeSet<&str>> = BTreeMap::new();
            let mut texts: BTreeSet<String> = BTreeSet::new();
            for (pos, value) in leader.iter().enumerate() {
                *per_value.entry(value.as_str()).or_default() += 1;
                per_token
                    .entry(self.token(pos, Some(d), &[]))
                    .or_default()
                    .insert(value.as_str());
                texts.insert(self.text_token(pos, Some(d), &[]));
            }
            let values = per_value.len();
            let tokens = per_token.len();
            let several_views = per_value.values().all(|&n| n >= 2);
            // No more cameras than views, the views counted as written too:
            // reading `3` and `0003` as one view must not rule out an axis.
            if values < 2 || values > tokens.max(texts.len()) || !several_views {
                continue;
            }
            let shared = per_token.values().filter(|v| v.len() >= 2).count();
            let fit = if shared == tokens {
                Fit::Full
            } else if shared > 0 {
                Fit::Partial
            } else {
                Fit::Disjoint
            };
            axes.push(Axis {
                dim: d,
                values,
                tokens,
                fit,
            });
        }
        for fit in [Fit::Full, Fit::Partial, Fit::Disjoint] {
            let mut picked: Vec<&Axis> = axes.iter().filter(|a| a.fit == fit).collect();
            if picked.is_empty() {
                continue;
            }
            if fit == Fit::Full {
                // The fewest values: a rig has fewer cameras than views.
                picked.sort_by_key(|a| (a.values, a.dim));
            } else {
                // Folder axes first (one camera per folder), then the
                // fewest values.
                picked.sort_by_key(|a| (!self.dims[a.dim].folder, a.values, a.dim));
            }
            let first = picked[0];
            let mut out: Vec<Option<usize>> = picked.iter().map(|a| Some(a.dim)).collect();
            // The transposed grid: the one axis of the view token as the
            // cameras, when it is about as plausible.
            if let [other] = self.view_dims(Some(first.dim))[..]
                && fit != Fit::Disjoint
                && 2 * first.values >= first.tokens
                && !out.contains(&Some(other))
            {
                out.push(Some(other));
            }
            if !self.dims[first.dim].folder {
                match fit {
                    Fit::Full => {}
                    Fit::Partial => out.push(None),
                    // Values that share no view token: as likely one camera
                    // whose names carry, say, a date.
                    Fit::Disjoint => out.insert(0, None),
                }
            }
            return out;
        }
        vec![None]
    }
    /// The literal text before the axis's leading field in its path
    /// component, without leading separators: a camera's id is it and the
    /// field's text (`cam` and `1`).
    fn prefix(&self, dim: usize) -> String {
        let field = self.dims[dim].fields[0];
        let mut seen = 0;
        let mut before: Option<&str> = None;
        for slot in &self.slots {
            match slot {
                Slot::Field => {
                    if seen == field {
                        break;
                    }
                    seen += 1;
                    before = None;
                }
                Slot::Lit(t) => before = Some(t),
            }
        }
        let text = before.map_or("", |t| t.rsplit('/').next().unwrap_or(""));
        text.trim_start_matches(|c: char| !c.is_alphanumeric())
            .to_string()
    }

    /// The cameras of this stream read with `camera` as its camera axis.
    fn candidates(&self, stream: usize, camera: Option<usize>, images: &[ImageFile]) -> Vec<Cand> {
        let mut groups: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for pos in 0..self.files.len() {
            let key = camera.map_or("", |d| self.leader(d)[pos].as_str());
            groups.entry(key).or_default().push(pos);
        }
        let prefix = camera.map(|d| self.prefix(d)).unwrap_or_default();
        groups
            .into_iter()
            .map(|(value, positions)| {
                let text: Vec<String> = positions
                    .iter()
                    .map(|&p| self.text_token(p, camera, images))
                    .collect();
                let mut tokens: Vec<String> = positions
                    .iter()
                    .map(|&p| self.token(p, camera, images))
                    .collect();
                // `01` beside `1` in one camera: two images, two views.
                if distinct(&tokens) < distinct(&text) {
                    tokens.clone_from(&text);
                }
                let disorder = self.disorder(&positions, camera).map(|i| {
                    let (a, b) = (positions[i], positions[i + 1]);
                    (
                        self.text_token(a, camera, images),
                        self.text_token(b, camera, images),
                    )
                });
                let dirs = positions
                    .iter()
                    .map(|&p| images[self.files[p]].dir().to_string())
                    .collect();
                Cand {
                    stream,
                    camera,
                    camera_value: camera.map(|_| format!("{prefix}{value}")),
                    positions,
                    tokens,
                    text,
                    disorder,
                    dirs,
                }
            })
            .collect()
    }

    /// The first of `positions` (in the runner's order) whose view numbers
    /// are larger than the next one's, when the order is not the numbers'
    /// (`+5.0` lists before `-2.5`, `1.5` before `1.25`).
    fn disorder(&self, positions: &[usize], camera: Option<usize>) -> Option<usize> {
        if self.unstructured {
            return None;
        }
        let dims = self.view_dims(camera);
        let key = |pos: usize| -> Vec<f64> {
            dims.iter()
                .map(|&e| self.leader(e)[pos].parse().unwrap_or(f64::NAN))
                .collect()
        };
        positions
            .windows(2)
            .position(|w| key(w[0]).partial_cmp(&key(w[1])) == Some(std::cmp::Ordering::Greater))
    }
}

/// The number of distinct strings of `items`.
fn distinct(items: &[String]) -> usize {
    items.iter().collect::<BTreeSet<_>>().len()
}

/// `a` and `b` determine each other.
fn one_to_one(a: &[String], b: &[String]) -> bool {
    let mut ab: BTreeMap<&str, &str> = BTreeMap::new();
    let mut ba: BTreeMap<&str, &str> = BTreeMap::new();
    a.iter().zip(b).all(|(x, y)| {
        *ab.entry(x).or_insert(y) == y.as_str() && *ba.entry(y).or_insert(x) == x.as_str()
    })
}

/// `a`'s value is a function of `b`'s: images that agree on `b` agree on
/// `a`.
fn function_of(a: &[String], b: &[String]) -> bool {
    let mut map: BTreeMap<&str, &str> = BTreeMap::new();
    a.iter()
        .zip(b)
        .all(|(x, y)| *map.entry(y).or_insert(x) == x.as_str())
}

/// `text` without leading and trailing separators (anything not a letter
/// or digit).
fn trim_name(text: &str) -> String {
    text.trim_matches(|c: char| !c.is_alphanumeric())
        .to_string()
}

/// One camera's images in a reading: a stream, or one value of its camera
/// axis.
#[derive(Debug, Clone)]
pub(super) struct Cand {
    stream: usize,
    camera: Option<usize>,
    /// The camera field's text with its literal prefix (`cam1`): the
    /// camera's id, and what matches its frames of another kind.
    camera_value: Option<String>,
    /// Positions in the stream's `files`, in natural order.
    positions: Vec<usize>,
    /// The view token of each image, read by value.
    tokens: Vec<String>,
    /// The view token of each image as written.
    text: Vec<String>,
    /// Two adjacent images, as written, whose view numbers go down in the
    /// runner's order, when some do.
    disorder: Option<(String, String)>,
    /// The folders its images lie in.
    dirs: BTreeSet<String>,
}

impl Cand {
    fn token_set(&self) -> BTreeSet<&str> {
        self.tokens.iter().map(String::as_str).collect()
    }

    fn shares_token(&self, other: &Cand) -> bool {
        let mine = self.token_set();
        other.tokens.iter().any(|t| mine.contains(t.as_str()))
    }

    /// The view tokens, read by value, in the order the runner lists the
    /// images.
    pub(super) fn tokens(&self) -> &[String] {
        &self.tokens
    }

    /// The view tokens as written, in the same order.
    pub(super) fn text_tokens(&self) -> &[String] {
        &self.text
    }

    /// Two adjacent view tokens, as written, that the runner lists against
    /// the order of their numbers, when it does: the images' order is then
    /// no pose file's row order.
    pub(super) fn disorder(&self) -> Option<&(String, String)> {
        self.disorder.as_ref()
    }

    pub(super) fn len(&self) -> usize {
        self.positions.len()
    }
}

/// One camera of a reading: its target images and, for a camera read with
/// a second stream, its laser frames.
#[derive(Debug, Clone)]
pub(super) struct CamReading {
    pub(super) target: Cand,
    pub(super) laser: Option<Cand>,
}

/// One way to read the folder: its cameras.
#[derive(Debug, Clone)]
pub(super) struct Reading {
    pub(super) cameras: Vec<CamReading>,
    /// How far from every first choice: readings sort on it.
    rank: usize,
}

impl Reading {
    /// The number of views, when the cameras share view tokens (or there is
    /// one camera): the distinct tokens over all cameras. `None` when some
    /// camera shares no token with the others, so the views are not known.
    pub(super) fn views(&self) -> Option<usize> {
        let cams = &self.cameras;
        if cams.len() > 1 {
            for (i, a) in cams.iter().enumerate() {
                let shares = cams
                    .iter()
                    .enumerate()
                    .any(|(j, b)| i != j && a.target.shares_token(&b.target));
                if !shares {
                    return None;
                }
            }
        }
        let all: BTreeSet<&str> = cams
            .iter()
            .flat_map(|c| c.target.tokens.iter().map(String::as_str))
            .collect();
        Some(all.len())
    }

    /// Whether a pose file of `poses` poses can pair with this reading (the
    /// pose-count veto): its view count is `poses`, or, when its cameras
    /// share no view token (so only their order could pair them), every
    /// camera has `poses` images.
    pub(super) fn fits_poses(&self, poses: usize) -> bool {
        match self.views() {
            Some(views) => views == poses,
            None => self.cameras.iter().all(|c| c.target.len() == poses),
        }
    }

    /// The images of each camera (target, laser), for telling readings
    /// apart.
    fn key(&self, layout: &Layout<'_>) -> Vec<(Vec<usize>, Vec<usize>)> {
        let mut key: Vec<(Vec<usize>, Vec<usize>)> = self
            .cameras
            .iter()
            .map(|c| {
                (
                    layout.files(&c.target),
                    c.laser
                        .as_ref()
                        .map(|l| layout.files(l))
                        .unwrap_or_default(),
                )
            })
            .collect();
        key.sort();
        key
    }
}

/// How the streams sharing folders and view tokens are read (S4).
#[derive(Debug, Clone, Copy, PartialEq)]
enum Grouping {
    /// Every stream is cameras of its own.
    Cameras,
    /// Stream `.1` holds the laser frames of stream `.0`'s cameras.
    Laser(usize, usize),
}

/// A folder's images as streams.
pub(super) struct Layout<'a> {
    images: &'a [ImageFile],
    streams: Vec<Stream>,
    /// Images that fit no stream, left out.
    pub(super) ignored: Vec<usize>,
}

/// At most this many stream-reading combinations are considered.
const COMBINATIONS: usize = 64;

impl<'a> Layout<'a> {
    pub(super) fn new(images: &'a [ImageFile]) -> Self {
        let mut groups: BTreeMap<(Vec<Slot>, &str), Vec<usize>> = BTreeMap::new();
        for (i, img) in images.iter().enumerate() {
            let (slots, _) = split(img.stem_path());
            groups.entry((slots, img.ext.as_str())).or_default().push(i);
        }
        let mut streams = Vec::new();
        let mut singles: BTreeMap<(&str, &str), Vec<usize>> = BTreeMap::new();
        for ((slots, _), files) in groups {
            if files.len() >= 2 {
                streams.push(Stream::structured(slots, files, images));
            } else {
                let img = &images[files[0]];
                singles
                    .entry((img.dir(), img.ext.as_str()))
                    .or_default()
                    .extend(files);
            }
        }
        let stream_dirs: BTreeSet<&str> = streams
            .iter()
            .flat_map(|s| s.files.iter().map(|&i| images[i].dir()))
            .collect();
        let mut ignored = Vec::new();
        let mut lone = Vec::new();
        for ((dir, _), files) in singles {
            if stream_dirs.contains(dir) {
                ignored.extend(files);
            } else if files.len() >= 2 {
                streams.push(Stream::unstructured(files, images));
            } else {
                lone.push(files);
            }
        }
        if streams.is_empty() {
            // Nothing but single images: each folder's are a camera.
            streams.extend(lone.into_iter().map(|f| Stream::unstructured(f, images)));
        } else {
            ignored.extend(lone.into_iter().flatten());
        }
        ignored.sort_by(|&a, &b| natural_cmp(&images[a].rel, &images[b].rel));
        // Streams in natural order of their first image.
        streams.sort_by(|a, b| natural_cmp(&images[a.files[0]].rel, &images[b.files[0]].rel));
        Self {
            images,
            streams,
            ignored,
        }
    }

    pub(super) fn ignored_paths(&self) -> impl Iterator<Item = &str> {
        self.ignored.iter().map(|&i| self.images[i].rel.as_str())
    }

    /// Image indices of `cand`, in natural order.
    pub(super) fn files(&self, cand: &Cand) -> Vec<usize> {
        let stream = &self.streams[cand.stream];
        cand.positions.iter().map(|&p| stream.files[p]).collect()
    }

    /// Every reading, the draft's first, without duplicates; `true` when
    /// more combinations existed than were considered.
    pub(super) fn readings(&self) -> (Vec<Reading>, bool) {
        let options: Vec<Vec<Option<usize>>> = self.streams.iter().map(Stream::options).collect();
        let (combos, truncated) = combinations(&options, COMBINATIONS);
        let mut readings = Vec::new();
        for (rank, combo) in combos {
            let cands: Vec<Vec<Cand>> = combo
                .iter()
                .enumerate()
                .map(|(s, &opt)| self.streams[s].candidates(s, options[s][opt], self.images))
                .collect();
            for (group_rank, grouping) in self.groupings(&cands) {
                readings.push(self.reading(&cands, &grouping, rank + group_rank));
            }
        }
        readings.sort_by_key(|r| r.rank);
        let mut seen = BTreeSet::new();
        readings.retain(|r| seen.insert(r.key(self)));
        (readings, truncated)
    }

    /// The ways the streams sharing folders and view tokens group into
    /// cameras, with their ranks (S4).
    fn groupings(&self, cands: &[Vec<Cand>]) -> Vec<(usize, Vec<Grouping>)> {
        let n = self.streams.len();
        let mut parent: Vec<usize> = (0..n).collect();
        fn root(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                i = parent[i];
            }
            i
        }
        for a in 0..n {
            for b in a + 1..n {
                if colocated(&cands[a], &cands[b]) {
                    let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
                    parent[ra.max(rb)] = ra.min(rb);
                }
            }
        }
        let mut components: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for s in 0..n {
            components.entry(root(&mut parent, s)).or_default().push(s);
        }
        let mut per_component: Vec<Vec<Grouping>> = Vec::new();
        for members in components.into_values().filter(|m| m.len() >= 2) {
            let mut hinted = Vec::new();
            let mut plain = Vec::new();
            for &a in &members {
                for &b in &members {
                    if a != b && laser_match(&cands[a], &cands[b]).is_some() {
                        if self.streams[b].name.to_ascii_lowercase().contains("laser") {
                            hinted.push(Grouping::Laser(a, b));
                        } else {
                            plain.push(Grouping::Laser(a, b));
                        }
                    }
                }
            }
            let mut opts = hinted;
            opts.push(Grouping::Cameras);
            opts.extend(plain);
            per_component.push(opts);
        }
        let sizes: Vec<usize> = per_component.iter().map(Vec::len).collect();
        let slots: Vec<Vec<()>> = sizes.iter().map(|&k| vec![(); k]).collect();
        let (combos, _) = combinations(&slots, COMBINATIONS);
        combos
            .into_iter()
            .map(|(rank, picks)| {
                let chosen = picks
                    .iter()
                    .enumerate()
                    .map(|(c, &k)| per_component[c][k])
                    .filter(|g| *g != Grouping::Cameras)
                    .collect();
                (rank, chosen)
            })
            .collect()
    }

    fn reading(&self, cands: &[Vec<Cand>], grouping: &[Grouping], rank: usize) -> Reading {
        let mut laser_of: BTreeMap<(usize, usize), Cand> = BTreeMap::new();
        let mut laser_streams = BTreeSet::new();
        for g in grouping {
            if let Grouping::Laser(a, b) = *g {
                laser_streams.insert(b);
                if let Some(matching) = laser_match(&cands[a], &cands[b]) {
                    for (i, j) in matching {
                        laser_of.insert((a, i), cands[b][j].clone());
                    }
                }
            }
        }
        let mut cameras = Vec::new();
        for (s, stream_cands) in cands.iter().enumerate() {
            if laser_streams.contains(&s) {
                continue;
            }
            for (i, cand) in stream_cands.iter().enumerate() {
                cameras.push(CamReading {
                    target: cand.clone(),
                    laser: laser_of.remove(&(s, i)),
                });
            }
        }
        cameras.sort_by(|a, b| {
            let fa = &self.images[self.files(&a.target)[0]].rel;
            let fb = &self.images[self.files(&b.target)[0]].rel;
            natural_cmp(fa, fb)
        });
        Reading { cameras, rank }
    }

    /// Camera ids for `reading`: the camera field with its literal prefix
    /// (`cam1`, `Cam2`), else the folder name when each camera has a folder
    /// of its own, else the stream's name; `cam0` for a single camera.
    pub(super) fn camera_ids(&self, reading: &Reading) -> Vec<String> {
        if reading.cameras.len() == 1 {
            return vec!["cam0".to_string()];
        }
        let plain: Vec<&Cand> = reading
            .cameras
            .iter()
            .map(|c| &c.target)
            .filter(|c| c.camera_value.is_none())
            .collect();
        let own_dirs = plain.iter().all(|c| c.dirs.len() == 1)
            && plain
                .iter()
                .map(|c| c.dirs.iter().next())
                .collect::<BTreeSet<_>>()
                .len()
                == plain.len();
        let mut used = Vec::new();
        reading
            .cameras
            .iter()
            .map(|c| {
                let cand = &c.target;
                let stream = &self.streams[cand.stream];
                let base = match &cand.camera_value {
                    Some(label) => label.clone(),
                    None => {
                        let dir = cand.dirs.iter().next().map(String::as_str).unwrap_or("");
                        let leaf = dir.rsplit('/').next().unwrap_or("");
                        if own_dirs && !leaf.is_empty() {
                            leaf.to_string()
                        } else if !stream.name.is_empty() {
                            stream.name.clone()
                        } else if !leaf.is_empty() {
                            leaf.to_string()
                        } else {
                            "cam".to_string()
                        }
                    }
                };
                unique_id(base, &mut used)
            })
            .collect()
    }

    /// The image pattern of `cand`: the simplest glob that matches exactly
    /// its images among `listing` (every file under the root), else the
    /// explicit list.
    pub(super) fn pattern(&self, cand: &Cand, listing: &BTreeSet<String>) -> ImagePattern {
        let files = self.files(cand);
        let rels: BTreeSet<&str> = files.iter().map(|&i| self.images[i].rel.as_str()).collect();
        let raw_exts: BTreeSet<&str> = files
            .iter()
            .map(|&i| self.images[i].raw_ext.as_str())
            .collect();
        let stream = &self.streams[cand.stream];
        let mut globs = Vec::new();
        if cand.dirs.len() == 1 {
            let mut g = Glob::new();
            if let Some(dir) = cand.dirs.iter().next().filter(|d| !d.is_empty()) {
                g.lit(dir).lit("/");
            }
            g.star().ext(&raw_exts);
            globs.push(g);
        }
        if !stream.unstructured {
            let view_dims = stream.view_dims(cand.camera);
            for digit in [false, true] {
                let pos0 = cand.positions[0];
                let mut g = Glob::new();
                let mut field = 0;
                for slot in &stream.slots {
                    match slot {
                        Slot::Lit(t) => {
                            g.lit(t);
                        }
                        Slot::Field => {
                            let dim = stream.dims.iter().position(|d| d.fields.contains(&field));
                            match dim {
                                Some(d) if view_dims.contains(&d) => {
                                    if let Some(sign) = stream.shapes[field].sign {
                                        g.lit(sign.encode_utf8(&mut [0; 4]));
                                    }
                                    if digit {
                                        g.digit_star();
                                    } else {
                                        g.star();
                                    }
                                }
                                // A constant field, the camera axis or an
                                // axis that follows it: its text is the same
                                // for every image of this camera.
                                _ => {
                                    g.lit(&stream.values[field][pos0]);
                                }
                            }
                            field += 1;
                        }
                    }
                }
                g.ext(&raw_exts);
                globs.push(g);
            }
        }
        for g in globs {
            let matched: BTreeSet<&str> = listing
                .iter()
                .map(String::as_str)
                .filter(|p| g.matches(p))
                .collect();
            if matched == rels {
                return ImagePattern::Glob {
                    pattern: g.render(),
                };
            }
        }
        ImagePattern::List {
            paths: files
                .iter()
                .map(|&i| PathBuf::from(&self.images[i].rel))
                .collect(),
        }
    }

    /// The regex body that captures `cand`'s view token from a file name:
    /// an optional head `(?:.*[^0-9])?` that ends before the group, the
    /// group spanning the view fields of the file name, and the rest of the
    /// name up to the extension. `None` when the token is not all in the
    /// file name, or the camera field lies inside it.
    ///
    /// A name matches the full regex `^BODY\.EXT$` only at the start of its
    /// last `k` numbers, `k` being the body's: the group captures the same
    /// text as the skeleton reads, which is what makes the regex safe to
    /// check by the skeleton. The head stops at digits, and also at a
    /// decimal point or a sign when the group's first number may carry one,
    /// so it never takes part of that number.
    pub(super) fn token_regex_body(&self, cand: &Cand) -> Option<String> {
        let stream = &self.streams[cand.stream];
        if stream.unstructured {
            return None;
        }
        let view_dims = stream.view_dims(cand.camera);
        if view_dims.is_empty() {
            return None;
        }
        let dim_of = |f: usize| stream.dims.iter().position(|d| d.fields.contains(&f));
        let in_name = |f: usize| !stream.field_in_dir[f];
        // Every view axis needs a field in the file name.
        if !view_dims
            .iter()
            .all(|&d| stream.dims[d].fields.iter().any(|&f| in_name(f)))
        {
            return None;
        }
        let is_view = |f: usize| dim_of(f).is_some_and(|d| view_dims.contains(&d));
        let n_fields = stream.field_in_dir.len();
        let view_fields: Vec<usize> = (0..n_fields)
            .filter(|&f| in_name(f) && is_view(f))
            .collect();
        let (&first, &last) = (view_fields.first()?, view_fields.last()?);
        // The camera axis (or one that follows it) inside the group would
        // make the token differ between cameras.
        if (first..=last).any(|f| dim_of(f).is_some() && !is_view(f)) {
            return None;
        }
        // The head stops before the group: never inside a number, nor at a
        // sign or a decimal point the group's first number may start with.
        let lead = stream.shapes[first];
        let mut stops = String::from("0-9");
        if lead.decimal {
            stops.push('.');
        }
        if lead.signed {
            stops.push_str(r"+\-");
        }
        let pos0 = cand.positions[0];
        let mut body = format!("(?:.*[^{stops}])?");
        let mut field = 0;
        let mut started = false;
        let mut before: Option<&str> = None;
        for slot in &stream.slots {
            match slot {
                Slot::Field => {
                    if field == first {
                        // The head cannot end on a character it stops at.
                        let stop = |c: char| {
                            (lead.decimal && c == '.') || (lead.signed && matches!(c, '+' | '-'))
                        };
                        if before.and_then(|t| t.chars().next_back()).is_some_and(stop) {
                            return None;
                        }
                        body.push_str("(?P<view>");
                        started = true;
                    }
                    if started {
                        let shape = stream.shapes[field];
                        if dim_of(field).is_some() {
                            // The first number's constant sign is left to the
                            // head, as the token is read without it.
                            if let Some(sign) = shape.sign.filter(|_| field != first) {
                                body.push_str(&regex_escape(sign.encode_utf8(&mut [0; 4])));
                            }
                            body.push_str(&shape.regex());
                        } else {
                            body.push_str(&regex_escape(&stream.values[field][pos0]));
                        }
                    }
                    if field == last {
                        body.push(')');
                    }
                    field += 1;
                }
                Slot::Lit(t) if started => body.push_str(&regex_escape(t)),
                Slot::Lit(t) => before = Some(t),
            }
        }
        Some(body)
    }

    /// Whether `cand`'s view token is one field (or a file name): an index
    /// rather than a composite such as a date and a time.
    pub(super) fn single_view_axis(&self, cand: &Cand) -> bool {
        let stream = &self.streams[cand.stream];
        stream.unstructured || stream.view_dims(cand.camera).len() <= 1
    }

    /// The on-disk extensions of `cand`'s images.
    pub(super) fn raw_exts(&self, cand: &Cand) -> BTreeSet<String> {
        self.files(cand)
            .iter()
            .map(|&i| self.images[i].raw_ext.clone())
            .collect()
    }

    /// A short description of `reading` for a person choosing between
    /// readings.
    pub(super) fn summary(&self, reading: &Reading, ids: &[String]) -> String {
        let n = reading.cameras.len();
        let mut text = format!(
            "{n} camera{} ({})",
            if n == 1 { "" } else { "s" },
            ids.join(", ")
        );
        let laser_streams: BTreeSet<&str> = reading
            .cameras
            .iter()
            .filter_map(|c| c.laser.as_ref())
            .map(|l| self.streams[l.stream].name.as_str())
            .collect();
        if !laser_streams.is_empty() {
            let lasers = reading.cameras.iter().filter(|c| c.laser.is_some()).count();
            text.push_str(if lasers == n {
                " with laser frames"
            } else {
                " (some with laser frames)"
            });
            let names: Vec<&str> = laser_streams
                .into_iter()
                .filter(|s| !s.is_empty())
                .collect();
            if !names.is_empty() {
                text.push_str(&format!(" ({})", names.join(", ")));
            }
        }
        match reading.views() {
            Some(v) => text.push_str(&format!(", {v} views")),
            None => text.push_str(", no view shared between cameras"),
        }
        text
    }
}

fn unique_id(base: String, used: &mut Vec<String>) -> String {
    let mut candidate = base.clone();
    let mut i = 1;
    while used.contains(&candidate) {
        candidate = format!("{base}_{i}");
        i += 1;
    }
    used.push(candidate.clone());
    candidate
}

/// Two streams' cameras share a folder and a view token.
fn colocated(a: &[Cand], b: &[Cand]) -> bool {
    a.iter().any(|x| {
        b.iter()
            .any(|y| !x.dirs.is_disjoint(&y.dirs) && x.shares_token(y))
    })
}

/// Each of `a`'s cameras matched to one of `b`'s, as frames of one camera:
/// sharing a folder and a view token, and the camera field's value when
/// both have one. `None` unless the matching is one to one and covers both.
fn laser_match(a: &[Cand], b: &[Cand]) -> Option<Vec<(usize, usize)>> {
    if a.len() != b.len() {
        return None;
    }
    let mut pairs = Vec::new();
    let mut taken = BTreeSet::new();
    for (i, x) in a.iter().enumerate() {
        let fits: Vec<usize> = b
            .iter()
            .enumerate()
            .filter(|(_, y)| {
                !x.dirs.is_disjoint(&y.dirs)
                    && x.shares_token(y)
                    && match (&x.camera_value, &y.camera_value) {
                        (Some(p), Some(q)) => p == q,
                        _ => true,
                    }
            })
            .map(|(j, _)| j)
            .collect();
        let [j] = fits[..] else {
            return None;
        };
        if !taken.insert(j) {
            return None;
        }
        pairs.push((i, j));
    }
    Some(pairs)
}

/// Every choice of one option per slot (`options[s]` the options of slot
/// `s`, first preferred), ordered by the sum of the chosen indices, at most
/// `cap` of them; `true` when there were more.
fn combinations<T>(options: &[Vec<T>], cap: usize) -> (Vec<(usize, Vec<usize>)>, bool) {
    let max_rank: usize = options.iter().map(|o| o.len().saturating_sub(1)).sum();
    let mut out = Vec::new();
    let mut truncated = false;
    for rank in 0..=max_rank {
        let mut current = Vec::with_capacity(options.len());
        if !enumerate(options, rank, &mut current, &mut out, cap) {
            truncated = true;
            break;
        }
    }
    (out, truncated)
}

/// Push every choice of total `rank` that extends `current`; `false` once
/// `out` is full.
fn enumerate<T>(
    options: &[Vec<T>],
    rank: usize,
    current: &mut Vec<usize>,
    out: &mut Vec<(usize, Vec<usize>)>,
    cap: usize,
) -> bool {
    let depth = current.len();
    if depth == options.len() {
        if rank != 0 {
            return true;
        }
        if out.len() == cap {
            return false;
        }
        let total = current.iter().sum();
        out.push((total, current.clone()));
        return true;
    }
    let room: usize = options[depth + 1..]
        .iter()
        .map(|o| o.len().saturating_sub(1))
        .sum();
    for k in 0..options[depth].len().max(1) {
        if k > rank || rank - k > room {
            continue;
        }
        current.push(k);
        let more = enumerate(options, rank - k, current, out, cap);
        current.pop();
        if !more {
            return false;
        }
    }
    true
}
