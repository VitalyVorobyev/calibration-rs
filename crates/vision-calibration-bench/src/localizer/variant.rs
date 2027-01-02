//! The corner localizers the study compares, as detector overrides.

use std::fmt;
use std::str::FromStr;

use anyhow::{Context, Result};
use vision_calibration_dataset::{
    CenterOfMassRefinerSpec, CornerRefinerSpec, DatasetSpec, SaddlePointRefinerSpec,
};

/// One corner localizer: ChESS's own centre of mass or the saddle point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Variant {
    /// ChESS with its centre-of-mass refinement (`refiner = { center_of_mass
    /// = {} }`).
    Chess,
    /// The manifest's own corner settings, unchanged: the detector's default
    /// where the manifest sets no refiner.
    Default,
    /// ChESS with the saddle-point refiner of this window radius (px).
    Saddle {
        /// Window radius in pixels (the refiner's default is 2).
        radius: u32,
    },
}

impl Variant {
    /// The default set: ChESS, and the saddle at radii 2 (its default), 3
    /// and 4.
    pub fn default_set() -> Vec<Self> {
        vec![
            Self::Chess,
            Self::Saddle { radius: 2 },
            Self::Saddle { radius: 3 },
            Self::Saddle { radius: 4 },
        ]
    }

    /// The manifest's `detector.chess_corners` with this localizer: the
    /// spec's other chess-corner settings are kept, the refiner is replaced.
    pub fn apply(self, spec: &mut DatasetSpec) {
        let refiner = match self {
            Self::Default => return,
            // Named: an absent refiner is the detector's default.
            Self::Chess => CornerRefinerSpec::CenterOfMass(CenterOfMassRefinerSpec::new()),
            Self::Saddle { radius } => {
                let mut saddle = SaddlePointRefinerSpec::new();
                saddle.radius = Some(radius);
                CornerRefinerSpec::SaddlePoint(saddle)
            }
        };
        let detector = spec.detector.get_or_insert_default();
        detector.chess_corners.get_or_insert_default().refiner = Some(refiner);
    }
}

impl fmt::Display for Variant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Chess => f.write_str("chess"),
            Self::Default => f.write_str("default"),
            Self::Saddle { radius } => write!(f, "saddle:r{radius}"),
        }
    }
}

impl FromStr for Variant {
    type Err = anyhow::Error;

    /// `chess`, `default`, `saddle` (radius 2) or `saddle:r<N>`.
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "chess" => Self::Chess,
            "default" => Self::Default,
            "saddle" => Self::Saddle { radius: 2 },
            other => {
                let radius = other
                    .strip_prefix("saddle:r")
                    .and_then(|r| r.parse().ok())
                    .with_context(|| {
                        format!(
                            "unknown localizer `{other}`: expected chess, default, saddle \
                             or saddle:r<N>"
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
