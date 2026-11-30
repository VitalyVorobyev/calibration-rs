//! Every complete dataset manifest the book shows is a valid manifest.
//!
//! The test scans `book/src/*.md` for ```` ```toml ```` blocks whose first
//! line that is neither blank nor a comment is `version = 1`: a whole
//! manifest, as opposed to a fragment (a `[target]` table, a project file,
//! a configuration patch), which is skipped. Each such block must
//! deserialize as a `DatasetSpec` (unknown keys are rejected, so a misspelt
//! field fails here), and then:
//!
//! - a block with an empty or absent `_unresolved` is a manifest a reader
//!   may run, so it must also pass `validate`, the structural checks that
//!   need no files on disk;
//! - a block that lists fields under `_unresolved` shows an unfinished
//!   draft, whose placeholders (an empty board, a convention to confirm)
//!   `validate` rejects by design; it only has to parse.
//!
//! A failure names the chapter and the line of the block's opening fence.

use std::path::{Path, PathBuf};

use vision_calibration_dataset::{DatasetSpec, validate};

/// A fenced TOML block: the line of its opening fence (1-based) and its
/// text, the fence's indentation removed.
struct Block {
    line: usize,
    text: String,
}

fn book_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../book/src")
}

/// The ```` ```toml ```` blocks of a Markdown text.
fn toml_blocks(markdown: &str) -> Vec<Block> {
    let mut blocks = Vec::new();
    let mut lines = markdown.lines().enumerate();
    while let Some((idx, line)) = lines.next() {
        let indent = line.len() - line.trim_start().len();
        let trimmed = line.trim_start();
        let Some(fence_char) = trimmed.chars().next().filter(|c| matches!(c, '`' | '~')) else {
            continue;
        };
        let fence_len = trimmed.chars().take_while(|&c| c == fence_char).count();
        if fence_len < 3 {
            continue;
        }
        let info = trimmed[fence_len..].trim();
        let is_toml = info
            .split(|c: char| c == ',' || c.is_whitespace())
            .next()
            .is_some_and(|lang| lang == "toml");
        let mut body = Vec::new();
        for (_, inner) in lines.by_ref() {
            let inner_trimmed = inner.trim_start();
            let closing = inner_trimmed
                .chars()
                .take_while(|&c| c == fence_char)
                .count();
            if closing >= fence_len && inner_trimmed[closing..].trim().is_empty() {
                break;
            }
            // Strip the fence's indentation (a block inside a list item).
            let strip = inner.len() - inner.trim_start().len();
            body.push(&inner[strip.min(indent)..]);
        }
        if is_toml {
            blocks.push(Block {
                line: idx + 1,
                text: body.join("\n"),
            });
        }
    }
    blocks
}

/// Whether a TOML block is a whole manifest: its first line that is
/// neither blank nor a comment is `version = 1`.
fn is_manifest(text: &str) -> bool {
    text.lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#'))
        .is_some_and(|l| l.split_whitespace().collect::<String>() == "version=1")
}

/// The problem with one block, if any.
fn check_block(text: &str) -> Result<(), String> {
    let spec: DatasetSpec =
        toml::from_str(text).map_err(|err| format!("does not parse as a manifest: {err}"))?;
    if spec.unresolved.is_empty() {
        validate(&spec).map_err(|err| format!("does not validate: {err}"))?;
    }
    Ok(())
}

#[test]
fn book_manifest_examples_are_valid() {
    let dir = book_dir();
    let mut chapters: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|err| panic!("reading {}: {err}", dir.display()))
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "md"))
        .collect();
    chapters.sort();

    let mut checked = 0;
    let mut failures = Vec::new();
    for chapter in &chapters {
        let text = std::fs::read_to_string(chapter)
            .unwrap_or_else(|err| panic!("reading {}: {err}", chapter.display()));
        let name = chapter.file_name().map_or_else(
            || chapter.display().to_string(),
            |n| n.to_string_lossy().into_owned(),
        );
        for block in toml_blocks(&text) {
            if !is_manifest(&block.text) {
                continue;
            }
            checked += 1;
            if let Err(why) = check_block(&block.text) {
                failures.push(format!(
                    "book/src/{name}:{}: the manifest block {why}",
                    block.line
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {checked} book manifest blocks are invalid:\n{}",
        failures.len(),
        failures.join("\n")
    );
    // The book does show manifests; finding none means the scan is broken.
    assert!(
        checked >= 3,
        "found only {checked} manifest blocks in the book"
    );
}

#[test]
fn scan_finds_blocks_and_skips_fragments() {
    let markdown = "\
Text.

```toml
# A comment first.

version = 1
topology = \"planar_intrinsics\"
```

```toml
[target]
kind = \"chessboard\"
```

- In a list:

  ```toml
  version = 1
  ```

```text
version = 1
```
";
    let blocks = toml_blocks(markdown);
    let lines: Vec<usize> = blocks.iter().map(|b| b.line).collect();
    assert_eq!(lines, [3, 10, 17]);
    let manifests: Vec<bool> = blocks.iter().map(|b| is_manifest(&b.text)).collect();
    assert_eq!(manifests, [true, false, true]);
    assert_eq!(blocks[2].text, "version = 1");
}

#[test]
fn a_finished_manifest_must_validate_and_a_draft_must_parse() {
    let finished = r#"
version = 1
topology = "planar_intrinsics"

[[cameras]]
id = "cam0"
images = { kind = "glob", pattern = "*.png" }

[target]
kind = "chessboard"
rows = 6
cols = 9
square_size_m = 0.025
"#;
    assert_eq!(check_block(finished), Ok(()));

    // The same manifest with the sniffer's empty board is a draft only while
    // it says so.
    let placeholder = finished
        .replace("rows = 6", "rows = 0")
        .replace("cols = 9", "cols = 0")
        .replace("square_size_m = 0.025", "square_size_m = 0.0");
    assert!(check_block(&placeholder).is_err());
    let draft = placeholder.replace(
        "topology = \"planar_intrinsics\"",
        "topology = \"planar_intrinsics\"\n_unresolved = [\"target\"]",
    );
    assert_eq!(check_block(&draft), Ok(()));

    // A misspelt key fails even in a draft.
    let misspelt = draft.replace("square_size_m", "square_size");
    assert!(check_block(&misspelt).is_err());
}
