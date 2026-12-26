//! `check-docs`: user-facing documentation carries no internal references.
//!
//! User-facing means the root README and CHANGELOG, the app README, the
//! book, and — for every crate that is published, to crates.io, PyPI or
//! npm — its README, its rustdoc (`//!` and `///` lines) and, for the Python package,
//! its Python sources. Dev-facing material (ADRs, proof notes, the roadmap,
//! the backlog, agent files) may be cited only from dev-facing docs.
//!
//! User-facing docs also state the current design rather than narrate how
//! it came about (the CHANGELOG, whose job that is, is exempt from that one
//! rule), and carry no machine-local paths.
//!
//! The check also keeps install snippets (`name = "X.Y"`) on the workspace's
//! current minor version, and keeps the book compiling: every chapter with a
//! Rust block is a doctest of the facade crate, and no chapter has a bare
//! code fence (rustdoc compiles a bare fence as Rust). The book has one
//! bibliography, `book/src/references.md`: a chapter cites a work by a link
//! to its entry there, every such link resolves, every entry is cited, and
//! no chapter carries a bibliographic entry of its own.

use anyhow::{Context, Result, bail};
use regex::Regex;
use std::fs;
use std::path::{Path, PathBuf};

/// One forbidden pattern and the reason it is forbidden.
struct Rule {
    name: &'static str,
    pattern: Regex,
    /// Whether the rule applies to the CHANGELOG too.
    in_changelog: bool,
    /// FNV-1a hashes of lowercase words the rule also forbids, for names
    /// that must not appear in the repository even as a pattern.
    words: &'static [u64],
}

impl Rule {
    fn is_match(&self, line: &str) -> bool {
        self.pattern.is_match(line)
            || (!self.words.is_empty()
                && line
                    .split(|c: char| !c.is_ascii_alphanumeric())
                    .any(|w| self.words.contains(&fnv1a(&w.to_ascii_lowercase()))))
    }
}

/// 64-bit FNV-1a.
fn fnv1a(word: &str) -> u64 {
    word.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Private dataset names, hashed with [`fnv1a`].
const PRIVATE_NAMES: &[u64] = &[0xa66f_2c75_ae39_41e0];

fn rules() -> Vec<Rule> {
    let rule = |name, pattern: &str| Rule {
        name,
        pattern: Regex::new(pattern).expect("static regex"),
        in_changelog: true,
        words: &[],
    };
    vec![
        rule("ADR reference", r"\bADRs?\b"),
        rule(
            "dev-docs path",
            r"(docs/|\.\./)(adrs|notes|internal)\b|\bbacklog\.md|\bROADMAP\.md",
        ),
        Rule {
            words: PRIVATE_NAMES,
            ..rule(
                "private dataset",
                r"privatedata|examples-private|(?i:puzzle 130|130×130 rig)",
            )
        },
        rule(
            "backlog id",
            r"\b[A-Z][A-Z0-9]*-[A-Z][A-Z0-9]+(-[A-Z0-9]+)*\b",
        ),
        rule(
            "agent workflow",
            r"AGENTS\.md|CLAUDE\.md|\.claude/|\bcodex\b|(?i:\bclaude\b)",
        ),
        rule("PR number", r"\(#\d+\)|\bPR ?#\d+|/pull/\d+"),
        // `repo#123`; a CHANGELOG's `[#123](…/issues/123)` link to the
        // public tracker is fine.
        rule("issue shorthand", r"\b[A-Za-z0-9_-]+#\d+\b"),
        rule(
            "track id",
            r"\bTrack [A-Z]\b|\b[A-Z]\d+[a-z]?-\d+\b|\bB\d[a-z]\b",
        ),
        rule("local path", r"/Users/|/home/[a-z]"),
        Rule {
            in_changelog: false,
            ..rule("history narration", r"(?i)\b(formerly|the former|legacy)\b")
        },
    ]
}

/// A user-facing file and which of its lines are documentation.
struct DocFile {
    path: PathBuf,
    /// Rust sources: only `//!` and `///` lines are user-facing.
    rustdoc_only: bool,
}

pub fn run(root: &Path) -> Result<()> {
    let files = user_facing_files(root)?;
    let rules = rules();
    let mut findings = Vec::new();

    for file in &files {
        let text = fs::read_to_string(&file.path)
            .with_context(|| format!("reading {}", file.path.display()))?;
        for (idx, line) in text.lines().enumerate() {
            if file.rustdoc_only && !is_rustdoc(line) {
                continue;
            }
            let changelog = file.path.ends_with("CHANGELOG.md");
            for rule in &rules {
                if (rule.in_changelog || !changelog) && rule.is_match(line) {
                    findings.push(format!(
                        "{}:{}: [{}] {}",
                        rel(root, &file.path),
                        idx + 1,
                        rule.name,
                        line.trim()
                    ));
                }
            }
        }
    }

    findings.extend(check_install_versions(root, &files)?);
    findings.extend(check_book_doctests(root)?);
    findings.extend(check_book_references(root)?);

    if findings.is_empty() {
        println!("check-docs: {} user-facing files clean", files.len());
        return Ok(());
    }
    for finding in &findings {
        eprintln!("{finding}");
    }
    bail!(
        "check-docs: {} finding(s); user-facing docs must not cite internal material and the book must compile",
        findings.len()
    )
}

fn is_rustdoc(line: &str) -> bool {
    let t = line.trim_start();
    t.starts_with("//!") || t.starts_with("///")
}

fn user_facing_files(root: &Path) -> Result<Vec<DocFile>> {
    let mut files = Vec::new();
    let mut push_md = |path: PathBuf| {
        files.push(DocFile {
            path,
            rustdoc_only: false,
        })
    };
    for name in ["README.md", "CHANGELOG.md", "apps/studio/README.md"] {
        push_md(root.join(name));
    }
    for dir in ["book/src"] {
        for path in walk(&root.join(dir), &["md"])? {
            push_md(path);
        }
    }

    let mut crates = published_crates(root)?;
    // Published to PyPI and npm, not to crates.io.
    for name in ["vision-calibration-py", "vision-calibration-wasm"] {
        let krate = root.join("crates").join(name);
        if krate.is_dir() && !crates.contains(&krate) {
            crates.push(krate);
        }
    }
    crates.sort();
    for krate in crates {
        let readme = krate.join("README.md");
        if readme.is_file() {
            files.push(DocFile {
                path: readme,
                rustdoc_only: false,
            });
        }
        for path in walk(&krate.join("src"), &["rs"])? {
            files.push(DocFile {
                path,
                rustdoc_only: true,
            });
        }
        for path in walk(&krate.join("python"), &["py", "pyi"])? {
            files.push(DocFile {
                path,
                rustdoc_only: false,
            });
        }
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(files)
}

/// Crates under `crates/` whose manifest does not say `publish = false`.
pub(crate) fn published_crates(root: &Path) -> Result<Vec<PathBuf>> {
    let mut crates = Vec::new();
    for entry in fs::read_dir(root.join("crates")).context("reading crates/")? {
        let dir = entry?.path();
        let manifest = dir.join("Cargo.toml");
        if !manifest.is_file() {
            continue;
        }
        let text = fs::read_to_string(&manifest)?;
        if !text.lines().any(|l| l.trim() == "publish = false") {
            crates.push(dir);
        }
    }
    crates.sort();
    Ok(crates)
}

/// Every file under `dir` with one of `exts`; empty if `dir` is absent.
fn walk(dir: &Path, exts: &[&str]) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    if !dir.is_dir() {
        return Ok(out);
    }
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for entry in fs::read_dir(&d).with_context(|| format!("reading {}", d.display()))? {
            let path = entry?.path();
            if path.is_dir() {
                stack.push(path);
            } else if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| exts.contains(&e))
            {
                out.push(path);
            }
        }
    }
    Ok(out)
}

/// Install snippets for workspace crates (`vision-… = "X.Y"`) must name the
/// workspace's current `X.Y`.
fn check_install_versions(root: &Path, files: &[DocFile]) -> Result<Vec<String>> {
    let manifest = fs::read_to_string(root.join("Cargo.toml"))?;
    let version = workspace_version(&manifest).context("[workspace.package] version not found")?;
    let snippets = [install_snippet(), install_command()];

    let mut findings = Vec::new();
    for file in files.iter().filter(|f| !f.rustdoc_only) {
        if file.path.ends_with("CHANGELOG.md") {
            continue;
        }
        let text = fs::read_to_string(&file.path)?;
        for (idx, line) in text.lines().enumerate() {
            if let Some(c) = snippets.iter().find_map(|s| s.captures(line))
                && !pin_is_current(&c[2], &version)
            {
                findings.push(format!(
                    "{}:{}: [stale version] `{}` pins {}, workspace is {version}",
                    rel(root, &file.path),
                    idx + 1,
                    &c[1],
                    &c[2]
                ));
            }
        }
    }
    Ok(findings)
}

/// The `[workspace.package] version`, whole (`X.Y.Z` or `X.Y.Z-pre`).
fn workspace_version(manifest: &str) -> Option<String> {
    Regex::new(r#"(?m)^\[workspace\.package\][^\[]*?^version = "([^"]+)""#)
        .expect("static regex")
        .captures(manifest)
        .map(|c| c[1].to_string())
}

/// Does an install line's pin name the workspace version? A pre-release is
/// selected only by its full version, so a pin with a pre-release part, or
/// any pin while the workspace is a pre-release, must be the whole version;
/// otherwise the pin is a prefix of it (`1`, `1.2`, `1.2.3`).
fn pin_is_current(pin: &str, version: &str) -> bool {
    if pin.contains('-') || version.contains('-') {
        return pin == version;
    }
    version == pin || version.starts_with(&format!("{pin}."))
}

/// A `vision-… = "X.Y"` (or `{ version = "X.Y" … }`) install line; captures
/// the crate name and the pin.
fn install_snippet() -> Regex {
    Regex::new(r#"^\s*(vision-[a-z-]+)\s*=\s*(?:\{\s*version\s*=\s*)?"([0-9][^"]*)""#)
        .expect("static regex")
}

/// A `cargo install vision-… --version X` or `cargo add vision-…@X` line;
/// captures the package and the pin.
fn install_command() -> Regex {
    Regex::new(r"(vision-[a-z-]+)(?:\s+--version\s+|@)([0-9][0-9A-Za-z.\-]*)")
        .expect("static regex")
}

/// The facade source that includes each book chapter as a doctest.
const BOOK_DOCTESTS: &str = "crates/vision-calibration/src/book_doctests.rs";

/// Opening code fences of a Markdown text as (line number, info string).
fn opening_fences(text: &str) -> Vec<(usize, String)> {
    let mut found = Vec::new();
    // The open fence: its character and length.
    let mut open: Option<(char, usize)> = None;
    for (idx, line) in text.lines().enumerate() {
        let trimmed = line.trim_start();
        let Some(ch) = trimmed.chars().next().filter(|c| matches!(c, '`' | '~')) else {
            continue;
        };
        let len = trimmed.chars().take_while(|&c| c == ch).count();
        if len < 3 {
            continue;
        }
        let info = trimmed[len..].trim();
        match open {
            None => {
                open = Some((ch, len));
                found.push((idx + 1, info.to_string()));
            }
            Some((open_ch, open_len)) if ch == open_ch && len >= open_len && info.is_empty() => {
                open = None;
            }
            Some(_) => {}
        }
    }
    found
}

/// Whether rustdoc compiles a block with this info string as Rust.
fn is_rust_info(info: &str) -> bool {
    info.is_empty()
        || info
            .split(|c: char| c == ',' || c.is_whitespace())
            .any(|token| {
                matches!(
                    token,
                    "rust" | "ignore" | "no_run" | "should_panic" | "compile_fail"
                ) || token.starts_with("edition")
            })
}

/// Every book chapter with a Rust block is included as a doctest of the
/// facade crate; no chapter has a bare fence; the include list names no
/// chapter that is gone or has no Rust block.
fn check_book_doctests(root: &Path) -> Result<Vec<String>> {
    let wired_text = fs::read_to_string(root.join(BOOK_DOCTESTS))
        .with_context(|| format!("reading {BOOK_DOCTESTS}"))?;
    let include =
        Regex::new(r#"include_str!\("[./]*book/src/([^"]+\.md)"\)"#).expect("static regex");
    let wired: Vec<String> = include
        .captures_iter(&wired_text)
        .map(|c| c[1].to_string())
        .collect();

    let book = root.join("book/src");
    let mut findings = Vec::new();
    let mut with_rust = Vec::new();
    for path in walk(&book, &["md"])? {
        let text = fs::read_to_string(&path)?;
        let name = path
            .strip_prefix(&book)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let mut has_rust = false;
        for (line, info) in opening_fences(&text) {
            if info.is_empty() {
                findings.push(format!(
                    "{}:{line}: [bare code fence] rustdoc compiles it as Rust; label it (`text` for output or a diagram)",
                    rel(root, &path)
                ));
            } else if is_rust_info(&info) {
                has_rust = true;
            }
        }
        if has_rust {
            with_rust.push(name);
        }
    }
    for name in &with_rust {
        if !wired.contains(name) {
            findings.push(format!(
                "book/src/{name}: [uncompiled chapter] has a Rust block but is not included in {BOOK_DOCTESTS}"
            ));
        }
    }
    for name in &wired {
        if !with_rust.contains(name) {
            findings.push(format!(
                "{BOOK_DOCTESTS}: [stale include] book/src/{name} is missing or has no Rust block"
            ));
        }
    }
    Ok(findings)
}

/// The book's bibliography, relative to the repository root.
const BOOK_REFERENCES: &str = "book/src/references.md";

/// The book has one bibliography: every `references.md#key` link of a
/// chapter resolves to an entry (`<a id="key"></a>`) of it, every entry is
/// cited by some chapter, and no chapter carries a bibliographic entry.
fn check_book_references(root: &Path) -> Result<Vec<String>> {
    let book = root.join("book/src");
    let bibliography = root.join(BOOK_REFERENCES);
    let entries = reference_ids(
        &fs::read_to_string(&bibliography).with_context(|| format!("reading {BOOK_REFERENCES}"))?,
    );
    let mut findings = Vec::new();
    for (idx, id) in entries.iter().enumerate() {
        if entries[..idx].contains(id) {
            findings.push(format!(
                "{BOOK_REFERENCES}: [duplicate reference] `{id}` is defined twice"
            ));
        }
    }
    let mut cited = Vec::new();
    for path in walk(&book, &["md"])? {
        if path == bibliography {
            continue;
        }
        let text = fs::read_to_string(&path)?;
        for (idx, line) in text.lines().enumerate() {
            for id in cited_reference_ids(line) {
                if !entries.contains(&id) {
                    findings.push(format!(
                        "{}:{}: [unknown reference] `{id}` has no entry in {BOOK_REFERENCES}",
                        rel(root, &path),
                        idx + 1
                    ));
                }
                cited.push(id);
            }
            if is_bibliographic_entry(line) {
                findings.push(format!(
                    "{}:{}: [reference outside the bibliography] move the entry to {BOOK_REFERENCES} and link it",
                    rel(root, &path),
                    idx + 1
                ));
            }
        }
    }
    for id in &entries {
        if !cited.contains(id) {
            findings.push(format!(
                "{BOOK_REFERENCES}: [uncited reference] no chapter links `{id}`"
            ));
        }
    }
    Ok(findings)
}

/// The entry keys of the bibliography, in order.
fn reference_ids(text: &str) -> Vec<String> {
    let anchor = Regex::new(r#"<a id="([^"]+)"></a>"#).expect("static regex");
    anchor
        .captures_iter(text)
        .map(|c| c[1].to_string())
        .collect()
}

/// The bibliography keys a chapter line links to.
fn cited_reference_ids(line: &str) -> Vec<String> {
    let link = Regex::new(r"\]\(references\.md#([^)\s]+)\)").expect("static regex");
    link.captures_iter(line).map(|c| c[1].to_string()).collect()
}

/// Whether a line is a bibliographic entry: an author list, a year in
/// parentheses, then a quoted or emphasized title.
fn is_bibliographic_entry(line: &str) -> bool {
    Regex::new(r#"\((1[89]|20)\d{2}[a-z]?\)\.\s+["“*]"#)
        .expect("static regex")
        .is_match(line)
}

pub(crate) fn rel(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .display()
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flagged_by(line: &str) -> Vec<&'static str> {
        rules()
            .into_iter()
            .filter(|r| r.is_match(line))
            .map(|r| r.name)
            .collect()
    }

    #[test]
    fn each_rule_flags_its_leak() {
        let cases = [
            ("See ADR 0012 for the schema.", "ADR reference"),
            ("[proof](../notes/rig-extrinsics.md)", "dev-docs path"),
            ("details in docs/internal/plan.md", "dev-docs path"),
            ("measured on privatedata/rig", "private dataset"),
            ("tracked as P3-BACKEND-COST", "backlog id"),
            ("blocked by CHORE-DEPS", "backlog id"),
            ("see AGENTS.md for the workflow", "agent workflow"),
            ("landed in (#123)", "PR number"),
            ("part of Track B", "track id"),
            ("landed with lab-ui L5-1", "track id"),
            ("the B3c slice", "track id"),
            ("recorded on the puzzle 130×130 rig", "private dataset"),
            ("drafted with Claude", "agent workflow"),
            ("see calibration-rs#120", "issue shorthand"),
            ("proposed as rpl-cmu/fact-rs#55", "issue shorthand"),
            ("open /Users/me/data/run.json", "local path"),
            ("the former fixed-point iteration", "history narration"),
            ("accepts legacy aliases", "history narration"),
        ];
        for (line, rule) in cases {
            assert!(flagged_by(line).contains(&rule), "{rule} missed: {line}");
        }
    }

    #[test]
    fn hashed_words_flag_whole_words_in_any_case() {
        let words: &'static [u64] = Box::leak(Box::new([fnv1a("hidden")]));
        let rule = Rule {
            name: "private dataset",
            pattern: Regex::new("^$").expect("static regex"),
            in_changelog: true,
            words,
        };
        assert!(rule.is_match("measured on the Hidden_ref set"));
        assert!(!rule.is_match("a hiddenness of the set"));
    }

    #[test]
    fn ordinary_prose_is_clean() {
        for line in [
            "Levenberg-Marquardt with a Brown-Conrady model and SE(3) poses.",
            "The `puzzle_130x130` layout and N-view triangulation.",
            "UTF-8 paths, an RGB-D sensor, and the Gauss-Newton step.",
            "Release notes live in the CHANGELOG.",
            "Fixed ([#124](https://github.com/o/r/issues/124)).",
            "Points on S2, a P3P solver, k1-k4 and L2 norms.",
            "A step can no longer change the parameters.",
        ] {
            assert!(flagged_by(line).is_empty(), "false positive: {line}");
        }
    }

    #[test]
    fn only_history_narration_skips_the_changelog() {
        let skipped: Vec<_> = rules()
            .into_iter()
            .filter(|r| !r.in_changelog)
            .map(|r| r.name)
            .collect();
        assert_eq!(skipped, ["history narration"]);
    }

    #[test]
    fn bibliography_links_and_entries_are_read() {
        assert_eq!(
            reference_ids(r#"- <a id="zhang-2000"></a>**Zhang, Z.** (2000). "A""#),
            vec!["zhang-2000"]
        );
        assert_eq!(
            cited_reference_ids(
                "see [Zhang (2000)](references.md#zhang-2000) and [x](references.md#y-1999)."
            ),
            vec!["zhang-2000", "y-1999"]
        );
        assert!(cited_reference_ids("the [References](references.md) page").is_empty());
    }

    #[test]
    fn a_bibliographic_entry_in_a_chapter_is_flagged() {
        assert!(is_bibliographic_entry(
            r#"- Nister, D. (2004). "An Efficient Solution." *IEEE TPAMI*."#
        ));
        assert!(is_bibliographic_entry(
            "Hartley & Zisserman (2004). *Multiple View Geometry*."
        ));
        assert!(!is_bibliographic_entry(
            "Algorithm 4.2 of [Hartley & Zisserman (2004)](references.md#hz)."
        ));
        assert!(!is_bibliographic_entry("released (2026). See below."));
    }

    #[test]
    fn fences_are_found_with_their_info_strings() {
        let text =
            "```rust,no_run\ncode\n```\n\n  ```\nbare\n  ```\n````text\n```\n````\n~~~toml\n~~~\n";
        let fences = opening_fences(text);
        let infos: Vec<_> = fences.iter().map(|(_, i)| i.as_str()).collect();
        assert_eq!(infos, ["rust,no_run", "", "text", "toml"]);
        assert_eq!(fences[1].0, 5);
    }

    #[test]
    fn rustdoc_compiles_bare_and_rust_fences() {
        for info in ["", "rust", "rust,no_run", "ignore", "no_run", "edition2021"] {
            assert!(is_rust_info(info), "{info:?} is Rust");
        }
        for info in ["text", "toml", "python", "bash", "json"] {
            assert!(!is_rust_info(info), "{info:?} is not Rust");
        }
    }

    #[test]
    fn install_snippets_carry_the_workspace_minor() {
        let manifest = "[workspace]\nmembers = []\n\n[workspace.package]\nversion = \"0.9.0\"\n";
        assert_eq!(workspace_version(manifest).as_deref(), Some("0.9.0"));

        let snippet = install_snippet();
        let pin = |line: &str| snippet.captures(line).map(|c| c[2].to_string());
        assert_eq!(pin(r#"vision-calibration = "0.8""#).as_deref(), Some("0.8"));
        assert_eq!(
            pin(r#"vision-mvg = { version = "0.9", features = ["synthetic"] }"#).as_deref(),
            Some("0.9")
        );
        assert_eq!(pin(r#"nalgebra = "0.34""#), None);
        assert_eq!(
            pin(r#"vision-calibration = "1.0.0-rc.1""#).as_deref(),
            Some("1.0.0-rc.1")
        );

        let command = install_command();
        let pin = |line: &str| command.captures(line).map(|c| c[2].to_string());
        assert_eq!(
            pin("cargo install vision-calibration-cli --version 1.0.0-rc.1").as_deref(),
            Some("1.0.0-rc.1")
        );
        assert_eq!(pin("cargo install vision-calibration-cli"), None);

        assert!(pin_is_current("0.9", "0.9.3"));
        assert!(pin_is_current("1", "1.2.0"));
        assert!(!pin_is_current("0.8", "0.9.3"));
        assert!(pin_is_current("1.0.0-rc.2", "1.0.0-rc.2"));
        assert!(!pin_is_current("1.0.0-rc.1", "1.0.0-rc.2"));
        assert!(!pin_is_current("1.0", "1.0.0-rc.2"));
    }
}
