//! Reading a [`DatasetSpec`] from a manifest file.

use std::path::{Path, PathBuf};

use crate::DatasetSpec;
use crate::moved::{MOVED_TARGET_KEYS, REMOVED_KEYS, removed_message};

/// Why a manifest file could not be loaded.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ManifestError {
    /// The file could not be read.
    #[error("cannot read manifest {}: {source}", path.display())]
    Io {
        /// The manifest path.
        path: PathBuf,
        /// The read failure.
        #[source]
        source: std::io::Error,
    },
    /// The file is not a valid manifest in its format.
    #[error("invalid manifest {}: {message}", path.display())]
    Parse {
        /// The manifest path.
        path: PathBuf,
        /// The TOML or JSON parser's message.
        message: String,
    },
    /// The manifest sets a key at a place it has moved from: a detection
    /// setting under `target` that now belongs under `detector`. The
    /// manifest is refused rather than read without the setting.
    #[error("invalid manifest {}: `{key}` moved to `{moved_to}`", path.display())]
    MovedKey {
        /// The manifest path.
        path: PathBuf,
        /// The key as the manifest sets it, as a dotted path
        /// (`target.min_confidence`).
        key: String,
        /// Where the key belongs now, as a dotted path
        /// (`detector.ringgrid.min_confidence`).
        moved_to: String,
    },
    /// The manifest sets a key that was removed. The manifest is refused
    /// rather than read without the setting.
    #[error("invalid manifest {}: {}", path.display(), removed_message(key, instead))]
    RemovedKey {
        /// The manifest path.
        path: PathBuf,
        /// The key as the manifest sets it, as a dotted path
        /// (`detector.chess_corners.strategy`).
        key: String,
        /// What to write instead.
        instead: String,
    },
}

impl ManifestError {
    /// The manifest field the error is about, as a dotted path: the key of
    /// [`MovedKey`](Self::MovedKey) and [`RemovedKey`](Self::RemovedKey);
    /// `None` for a read failure or
    /// text that does not parse, which are about the manifest file as a
    /// whole (the parser's message gives the position).
    pub fn field(&self) -> Option<String> {
        match self {
            Self::Io { .. } | Self::Parse { .. } => None,
            Self::MovedKey { key, .. } | Self::RemovedKey { key, .. } => Some(key.clone()),
        }
    }
}

impl DatasetSpec {
    /// Read a manifest file: TOML for a `.toml` extension, JSON otherwise.
    ///
    /// This parses the manifest only; [`validate`](crate::validate) checks it
    /// against the dataset folder, and the dataset runner does so before it
    /// reads any image.
    ///
    /// # Errors
    ///
    /// [`ManifestError::Io`] when the file cannot be read,
    /// [`ManifestError::MovedKey`] when it sets a key at a place the key has
    /// moved from, [`ManifestError::RemovedKey`] when it sets a key that was
    /// removed, [`ManifestError::Parse`] when it is otherwise not a
    /// manifest.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, ManifestError> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).map_err(|source| ManifestError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let is_toml = path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("toml"));
        let parsed = if is_toml {
            toml::from_str(&text).map_err(|err| err.to_string())
        } else {
            serde_json::from_str(&text).map_err(|err| err.to_string())
        };
        parsed.map_err(|message| {
            // The typed error of a moved or a removed key, found in the text
            // by its path; the parser only gives a message.
            let value: Option<serde_json::Value> = if is_toml {
                toml::from_str(&text).ok()
            } else {
                serde_json::from_str(&text).ok()
            };
            let set = |key: &str| {
                let pointer = format!("/{}", key.replace('.', "/"));
                value
                    .as_ref()
                    .is_some_and(|v| v.pointer(&pointer).is_some())
            };
            let path = path.to_path_buf();
            if let Some((key, moved_to)) = MOVED_TARGET_KEYS.iter().find(|(key, _)| set(key)) {
                ManifestError::MovedKey {
                    path,
                    key: key.to_string(),
                    moved_to: moved_to.to_string(),
                }
            } else if let Some((key, instead)) = REMOVED_KEYS.iter().find(|(key, _)| set(key)) {
                ManifestError::RemovedKey {
                    path,
                    key: key.to_string(),
                    instead: instead.to_string(),
                }
            } else {
                ManifestError::Parse { path, message }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MANIFEST_TOML: &str = r#"
version = 1
topology = "planar_intrinsics"

[[cameras]]
id = "cam0"

[cameras.images]
kind = "glob"
pattern = "*.png"

[target]
kind = "chessboard"
rows = 7
cols = 11
square_size_m = 0.03
"#;

    #[test]
    fn reads_toml_and_json_by_extension() {
        let dir = std::env::temp_dir().join(format!("vc-manifest-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let toml_path = dir.join("dataset.toml");
        std::fs::write(&toml_path, MANIFEST_TOML).unwrap();
        let spec = DatasetSpec::from_path(&toml_path).unwrap();
        let json_path = dir.join("dataset.json");
        std::fs::write(&json_path, serde_json::to_string(&spec).unwrap()).unwrap();
        let again = DatasetSpec::from_path(&json_path).unwrap();
        assert_eq!(again.cameras.len(), 1);
        assert_eq!(again.topology, spec.topology);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn names_the_file_on_failure() {
        let missing = DatasetSpec::from_path("no/such/dataset.toml").unwrap_err();
        assert!(matches!(missing, ManifestError::Io { .. }));
        assert!(missing.to_string().contains("no/such/dataset.toml"));

        let dir = std::env::temp_dir().join(format!("vc-manifest-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bad = dir.join("dataset.json");
        std::fs::write(&bad, "{ not json").unwrap();
        let err = DatasetSpec::from_path(&bad).unwrap_err();
        assert!(matches!(err, ManifestError::Parse { .. }));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Every variant and the field it names; `field` matches exhaustively,
    /// so a new variant does not build until it has its decision there.
    #[test]
    fn every_variant_names_its_field_or_none() {
        let table = [
            ManifestError::Io {
                path: "d.toml".into(),
                source: std::io::Error::from(std::io::ErrorKind::NotFound),
            },
            ManifestError::Parse {
                path: "d.toml".into(),
                message: "expected `=`".into(),
            },
        ];
        for error in table {
            assert_eq!(error.field(), None, "{error}");
        }
        let moved = ManifestError::MovedKey {
            path: "d.toml".into(),
            key: "target.min_confidence".into(),
            moved_to: "detector.ringgrid.min_confidence".into(),
        };
        assert_eq!(moved.field().as_deref(), Some("target.min_confidence"));
    }

    /// A manifest with a removed key fails with the typed error, in TOML and
    /// in JSON.
    #[test]
    fn a_removed_key_is_a_typed_error() {
        let dir = std::env::temp_dir().join(format!("vc-manifest-removed-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let old = format!("{MANIFEST_TOML}\n[detector.chess_corners]\nstrategy = \"radon\"\n");
        let toml_path = dir.join("dataset.toml");
        std::fs::write(&toml_path, &old).unwrap();
        let json_path = dir.join("dataset.json");
        let value: serde_json::Value = toml::from_str(&old).unwrap();
        std::fs::write(&json_path, value.to_string()).unwrap();
        for path in [toml_path, json_path] {
            let err = DatasetSpec::from_path(&path).unwrap_err();
            assert!(matches!(err, ManifestError::RemovedKey { .. }), "{err}");
            assert_eq!(
                err.field().as_deref(),
                Some("detector.chess_corners.strategy")
            );
            assert!(err.to_string().contains("leave it out"), "{err}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A manifest that keeps a detection setting under `target` fails with
    /// the typed error naming the new place, in TOML and in JSON; the same
    /// setting under `detector` reads.
    #[test]
    fn a_moved_key_is_a_typed_error_naming_its_new_place() {
        let dir = std::env::temp_dir().join(format!("vc-manifest-moved-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let old = MANIFEST_TOML.replace(
            "square_size_m = 0.03",
            "square_size_m = 0.03\nmeasure_blur = true",
        );
        let toml_path = dir.join("dataset.toml");
        std::fs::write(&toml_path, &old).unwrap();
        let err = DatasetSpec::from_path(&toml_path).unwrap_err();
        let ManifestError::MovedKey { key, moved_to, .. } = &err else {
            panic!("{err}");
        };
        assert_eq!(key, "target.measure_blur");
        assert_eq!(moved_to, "detector.measure_blur");
        assert!(
            err.to_string()
                .contains("`target.measure_blur` moved to `detector.measure_blur`"),
            "{err}"
        );

        let mut value: serde_json::Value =
            serde_json::to_value(toml::from_str::<toml::Table>(&old).unwrap()).unwrap();
        let json_path = dir.join("dataset.json");
        std::fs::write(&json_path, value.to_string()).unwrap();
        let err = DatasetSpec::from_path(&json_path).unwrap_err();
        assert!(
            matches!(&err, ManifestError::MovedKey { key, .. } if key == "target.measure_blur"),
            "{err}"
        );

        // Moved where it belongs, the manifest reads.
        value["target"]
            .as_object_mut()
            .unwrap()
            .remove("measure_blur");
        value["detector"] = serde_json::json!({ "measure_blur": true });
        std::fs::write(&json_path, value.to_string()).unwrap();
        let spec = DatasetSpec::from_path(&json_path).unwrap();
        assert_eq!(spec.detector.unwrap().measure_blur, Some(true));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
