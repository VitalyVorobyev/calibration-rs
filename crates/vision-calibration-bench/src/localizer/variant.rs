//! The corner localizers the study compares, as detector overrides.

use std::fmt;
use std::str::FromStr;

use anyhow::{Context, Result};
use serde_json::json;
use vision_calibration_dataset::{ChessCornersDetectorSpec, DatasetSpec};

/// One corner localizer: ChESS's own centre of mass, the Radon strategy, or
/// ChESS with a refiner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Variant {
    /// ChESS with its centre-of-mass refinement (`refiner = { center_of_mass
    /// = {} }`).
    Chess,
    /// The manifest's own corner settings, unchanged: the detector's default
    /// where the manifest sets no refiner.
    Default,
    /// The Radon strategy (detector and its own peak fit).
    Radon,
    /// ChESS with the saddle-point refiner of this window radius (px).
    Saddle {
        /// Window radius in pixels (the refiner's default is 2).
        radius: u32,
    },
    /// ChESS with the Radon locator; `keep_chess` keeps a ChESS corner the
    /// locator does not match instead of dropping it.
    Locator {
        /// `on_unmatched = "keep_chess"` instead of `"drop"`.
        keep_chess: bool,
    },
}

impl Variant {
    /// The default set: ChESS, Radon, the saddle at radii 2 (its default),
    /// 3 and 4, and the locator both ways.
    pub fn default_set() -> Vec<Self> {
        vec![
            Self::Chess,
            Self::Radon,
            Self::Saddle { radius: 2 },
            Self::Saddle { radius: 3 },
            Self::Saddle { radius: 4 },
            Self::Locator { keep_chess: false },
            Self::Locator { keep_chess: true },
        ]
    }

    /// The manifest's `detector.chess_corners` with this localizer: the
    /// spec's other chess-corner settings are kept, the strategy and the
    /// refiner are replaced.
    pub fn apply(self, spec: &mut DatasetSpec) -> Result<()> {
        if self == Self::Default {
            return Ok(());
        }
        let base = spec
            .detector
            .as_ref()
            .and_then(|d| d.chess_corners)
            .unwrap_or_default();
        let mut value = serde_json::to_value(base).context("serialize chess_corners")?;
        let map = value
            .as_object_mut()
            .context("chess_corners serializes as a table")?;
        map.remove("strategy");
        map.remove("refiner");
        match self {
            // Named: an absent refiner is the detector's default.
            Self::Chess => {
                map.insert("refiner".into(), json!({ "center_of_mass": {} }));
            }
            Self::Default => unreachable!("returned above"),
            Self::Radon => {
                map.insert("strategy".into(), json!("radon"));
            }
            Self::Saddle { radius } => {
                map.insert(
                    "refiner".into(),
                    json!({ "saddle_point": { "radius": radius } }),
                );
            }
            Self::Locator { keep_chess } => {
                let on_unmatched = if keep_chess { "keep_chess" } else { "drop" };
                map.insert(
                    "refiner".into(),
                    json!({ "radon_locator": { "on_unmatched": on_unmatched } }),
                );
            }
        }
        let chess: ChessCornersDetectorSpec =
            serde_json::from_value(value).context("chess_corners override")?;
        let mut detector = spec.detector.unwrap_or_default();
        detector.chess_corners = Some(chess);
        spec.detector = Some(detector);
        Ok(())
    }
}

impl fmt::Display for Variant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Chess => f.write_str("chess"),
            Self::Default => f.write_str("default"),
            Self::Radon => f.write_str("radon"),
            Self::Saddle { radius } => write!(f, "saddle:r{radius}"),
            Self::Locator { keep_chess: false } => f.write_str("locator"),
            Self::Locator { keep_chess: true } => f.write_str("locator:keep"),
        }
    }
}

impl FromStr for Variant {
    type Err = anyhow::Error;

    /// `chess`, `default`, `radon`, `saddle` (radius 2) or `saddle:r<N>`, `locator`
    /// (drop) or `locator:keep`.
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "chess" => Self::Chess,
            "default" => Self::Default,
            "radon" => Self::Radon,
            "saddle" => Self::Saddle { radius: 2 },
            "locator" => Self::Locator { keep_chess: false },
            "locator:keep" => Self::Locator { keep_chess: true },
            other => {
                let radius = other
                    .strip_prefix("saddle:r")
                    .and_then(|r| r.parse().ok())
                    .with_context(|| {
                        format!(
                            "unknown localizer `{other}`: expected chess, default, radon, \
                             saddle, saddle:r<N>, locator or locator:keep"
                        )
                    })?;
                Self::Saddle { radius }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() {
        for v in Variant::default_set() {
            assert_eq!(v.to_string().parse::<Variant>().unwrap(), v);
        }
        assert_eq!("default".parse::<Variant>().unwrap(), Variant::Default);
        assert_eq!(Variant::Default.to_string(), "default");
        assert!("nope".parse::<Variant>().is_err());
    }
}
