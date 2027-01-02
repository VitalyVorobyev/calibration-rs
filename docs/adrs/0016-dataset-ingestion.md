# ADR 0016: Dataset Ingestion

## Context

Datasets arrive in arbitrary layouts: per-camera folders or tiled
multi-camera strips, vendor-specific robot-pose files, target and laser
frames side by side. Users should not copy or rename gigabytes of images to
fit a convention. Robot poses are the most dangerous input: KUKA, ABB, UR
and Fanuc disagree on at least one of transform direction, rotation format
and units, and a wrong guess yields a plausible-looking, wrong calibration.

## Decision

### One manifest is the only on-disk input format

`DatasetSpec` (`dataset.toml`, `vision-calibration-dataset`) describes a
dataset in place: per-camera image sources (glob or list, optional ROI,
optional laser frames), the target (`TargetSpec`, tagged on `kind`), robot
poses with a column mapping onto canonical fields, the topology (which of
the seven problem types), how images pair across cameras and with poses
(`by_index` or a shared filename token), the pose convention, an optional
laser-extraction table and, for laser rigs, the frozen upstream
calibration.

`[target]` is the board's geometry only, `[detector]` (`DetectorSpec`) how
it is detected: the corner detector (`chess_corners`), the ring-grid centre
estimator and confidence floor (`ringgrid`), `measure_blur` and the per-view
feature floor. A setting for a target family that does not read it is an
error when it would change anything. The target denies unknown keys, and the
three detection keys it held through 1.0.0-rc.1 (`center_method`,
`min_confidence`, `measure_blur`) are refused by name with their new place
(`dataset/src/moved.rs`) rather than ignored; the manifest version stayed 1
for that move, a one-off exception the maintainer took (2026-11-30) because
only optional keys moved and an old manifest fails loudly instead of being
misread. The corner settings that went with chess-corners 3.0 (`strategy`,
`covariance`, `refiner.radon_locator` and the saddle point's three limits)
are refused the same way, from one list with what to write instead
(`REMOVED_KEYS`), and the version stays 1 on the same grounds. The detector
crate's runtime configs keep geometry and tuning
together (one `DetectorConfig` per detection, the cache key's input), so
the move left every detection-cache key unchanged.

The problem types' `*Input` structs are internal IR, built from a manifest
by per-problem converters in `dataset_runner` (`build_<problem>_input`, one
per topology, each returning its own typed run result); they may change
freely. `DatasetSpec::from_path` reads a TOML or JSON manifest.

### Ambiguity fails fast

Nothing that changes a result's meaning is defaulted (AGENTS.md §5):

- The pose convention is three closed enums — transform direction,
  rotation format, translation units — with no defaults, required whenever
  robot poses are given. A new vendor convention is a code change, not a
  manifest option.
- `_unresolved` lists fields a manifest generator could not determine;
  a manifest with entries there is rejected, and the app blocks Run until
  they are filled.
- Ambiguity that survives validation (an inconsistent pairing) is the typed
  `AskUser { field, prompt, suggestions }` error: the app asks, and `vcal`
  prints the question and exits with status 1.
- Empty globs, too few features per view and laser fields on a non-laser
  topology are typed errors, never silently skipped.
- Algorithm tuning with safe defaults (detector and laser-extraction
  parameters) is not ambiguity and may be omitted.

The manifest generator is heuristic (file names, extensions, vendor
signatures); it fills what it can determine and lists the rest. It reads a
layout by structure, never from a list of known layouts: path skeletons with
digit fields make streams, a field that forms a grid with the others is a
camera axis, streams in different folders sharing view tokens are cameras of
one rig, and a pose file's row count rules out readings with another view
count. Every image pattern and pairing it emits is checked against the full
file listing; `by_index` only where every camera has every view in the same
order, a generated token regex where the file names carry the view. A layout
with several plausible readings (a grid either way round, two streams in one
folder as one camera's target and laser frames or as two cameras) is a draft
with `cameras` in `_unresolved` and the other readings beside it
(`sniff_folder_report`); a name such as `laser` only orders them. The proof
is a synthetic sweep of layout families asserting the generator is never
confidently wrong.

### Detection is cached by content

Each detection is cached in one JSON file per entry under a per-dataset
root, written by atomic rename. Its key has three parts:
- the image-content hash;
- the detector name;
- a hash of the detector config serialized with sorted keys, together with
  the detect crate's release, the versions of the detection crates it wraps,
  and the detector's output revision.

The hash is of the bytes, so moving or touching an image keeps its entry,
and upgrading the detector stack recomputes. The cache is disposable: no
versions or migrations, so a format change re-detects. The converters take
a `Detection` mode: `Cached`, `Refresh` (bypass reads, for local detector
edits that change no version) or `Uncached`. The cache is a trait
(`DetectionCache`) with a filesystem default.

A project's runs use the cache in the project folder, `<project>/.detections`
([ADR 0033](0033-projects-and-runs.md)), as `vcal run` uses `.detections`
next to its manifest; content-addressed keys make the two safe to share
when the project folder is the manifest's. A project run also records the
sorted set of keys it read, which its input digest covers.

A detection's detail (`DetectionDetail`: the features with the per-kind
overlay data, the rejected candidates with their reasons and the image's
outcome; `DetectorConfig::detect_detailed`) is a second entry under the same
key, `<key>.detail.json`, through two defaulted `DetectionCache` methods
(`get_detail`, `put_detail`), so an existing cache implementation keeps
compiling and stores no detail. It is not a field of the features entry: a
calibration would parse two to three times more JSON per image to ignore it.
Only `dataset_runner::detection_detail` reads or writes it, never a
calibration, and it is outside a project run's key digest (it cannot change
a result). The same key ties the overlay to the detection the run used;
`detection_detail` checks the detail's features against the cached ones and
returns `RunError::DetailMismatch` rather than show a detection the run did
not read. The key carries the release, so the detail's shape needs no
version of its own. The detail of the ChArUco and PuzzleBoard detectors
reads `calib-targets`' `diagnostics` feature, which the `charuco` and
`puzzleboard` features enable: on real images of every target kind it leaves
`detect`'s features bit-identical and its time unchanged.

### Laser extraction is injected

The published crates depend on no laser-pixel extractor. The pipeline
defines an open `LaserPixelExtractor` trait and owns everything around the
call (cache, decode, ROI crop, lifting to source coordinates); the app
supplies its own line finder (`studio-core`'s `line_finder`, a module without
calibration types, meant to move to `vision-metrology`), the bench an
implementation over `vision-metrology`, tests a deterministic fake. Laser pixels are cached under
the detector name `laser:<extractor>`, so changing extractors re-detects.
A laser rig's per-view target poses are computed from the laser dataset's
own robot poses through the frozen hand-eye chain, so laser views need not
match the upstream calibration's views.

The runner also owns what holds for any extractor's points, and applies it
to them after the cache, so neither setting is part of the cache key: first
`target_margin_m` leaves out points off the target, then `line_sigma_px`
corrects the rest for the pattern under the line. The correction reads the
target image of the same camera and view, whatever its detection gave, but
never one the user excluded; a laser frame without an image to read is an
error, never left uncorrected. It has no default width: the number belongs
to an extractor and a laser's focus. It is one function
(`dataset_runner::correct_pattern_shift`), public because points measured
with the calibration need the same correction. Its filter constants are
fixed. Evidence (private captures, not published): the gap between
neighbouring lines fell when judged across captures, and with the target
image of another pose the effect vanishes.

## Consequences

- One schema means one form, one validator and one reproducible artefact
  per dataset.
- Manifests are more verbose than a folder convention; the price buys out
  the most common silent failure in hand-eye calibration.
- Re-running with unchanged detection is near-free, which makes A/B
  comparisons cheap.
- Library users who drive the laser converters must supply an extractor;
  there is no built-in fallback.

## Alternatives rejected

- **A folder convention** — forces users to copy and reshape their data.
- **`*Input` JSON as the user format** — not designed for hand authoring,
  embeds nalgebra serde shapes and would freeze internal types.
- **Defaulting the pose convention** — wrong on roughly half of real
  datasets, silently.
- **A git dependency on the extractor** — breaks `cargo publish`. It was the
  only way before `vision-metrology` reached crates.io (0.2.0, December 2026).
- **One generic `build_input::<P>`** — the converters return different
  typed results and three need a laser extractor; a generic entry point
  needs a trait with associated types and a runtime error for a missing
  extractor.
