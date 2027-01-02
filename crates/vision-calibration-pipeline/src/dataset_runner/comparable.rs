//! A configuration in the form in which two runs are compared, and the reading
//! of the one that a run of 1.x recorded.
//!
//! `intrinsics_init.hold_fixed_k1_k2` was `false` by default in 1.x and is
//! `true` now, and each version leaves its default out. So the key alone does
//! not say what a run did.

use serde::{Deserialize, Deserializer, de::Error};
use serde_json::{Map, Value};

use super::CalibrationConfig;
use crate::common::config::{CameraConfig, CameraOverride, IntrinsicsInitConfig, rig_camera_for};
use crate::common::former_backend;

const KEY: &str = "hold_fixed_k1_k2";

impl CalibrationConfig {
    /// The configuration as JSON, with `hold_fixed_k1_k2` only where it is on
    /// and a camera holds a `k1` or `k2`: elsewhere it changes nothing.
    pub(crate) fn comparable(&self) -> Value {
        let acts = self.holds_radial_terms();
        let mut value = serde_json::to_value(self).expect("a configuration serializes to JSON");
        for_each_init(&mut value, &mut |init| {
            init.remove(KEY);
            if acts {
                init.insert(KEY.into(), true.into());
            }
        });
        value
    }

    fn holds_radial_terms(&self) -> bool {
        match self {
            Self::PlanarIntrinsics(c) => c.intrinsics_init.holds_radial_terms(&c.camera),
            Self::SingleCamHandeye(c) => c.intrinsics_init.holds_radial_terms(&c.camera),
            Self::LaserlineDevice(c) => c.intrinsics_init.holds_radial_terms(&c.camera),
            Self::RigExtrinsics(c) => rig(&c.intrinsics_init, &c.camera, &c.camera_overrides),
            Self::RigHandeye(c) => rig(&c.intrinsics_init, &c.camera, &c.camera_overrides),
            Self::RigHandeyeLaserline(c) => {
                let c = &c.handeye;
                rig(&c.intrinsics_init, &c.camera, &c.camera_overrides)
            }
            Self::RigLaserlineDevice(_) => false,
        }
    }
}

fn rig(init: &IntrinsicsInitConfig, camera: &CameraConfig, overrides: &[CameraOverride]) -> bool {
    let camera_of = |o: &CameraOverride| rig_camera_for(camera, overrides, o.camera);
    init.holds_radial_terms(camera)
        || overrides
            .iter()
            .any(|o| init.holds_radial_terms(&camera_of(o)))
}

/// Reads the configuration of a run's record. Where a run of 1.x held a `k1`
/// or `k2` without naming `hold_fixed_k1_k2`, it ran with `false`.
pub(crate) fn read_recorded<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<CalibrationConfig, D::Error> {
    let mut value = Value::deserialize(deserializer)?;
    let config: CalibrationConfig =
        serde_json::from_value(value.clone()).map_err(D::Error::custom)?;
    if !(former_backend::is_in(&value) && config.holds_radial_terms()) {
        return Ok(config);
    }
    for_each_init(&mut value, &mut |init| {
        init.entry(KEY).or_insert(false.into());
    });
    serde_json::from_value(value).map_err(D::Error::custom)
}

/// Calls `f` on every `intrinsics_init` table.
fn for_each_init(config: &mut Value, f: &mut impl FnMut(&mut Map<String, Value>)) {
    if let Value::Object(fields) = config {
        for (key, value) in fields {
            match value {
                Value::Object(init) if key == "intrinsics_init" => f(init),
                other => for_each_init(other, f),
            }
        }
    }
}
