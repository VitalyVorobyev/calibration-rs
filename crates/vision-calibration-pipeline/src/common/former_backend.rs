//! The `backend` of a `solver` table, which chose between two solvers in 1.x.
//! There is one solver now, and the key is never written; but every 1.x
//! version wrote it into every configuration, so reading accepts its two
//! values.

use serde::{Deserialize, Deserializer, de::Error};
use serde_json::{Map, Value};

/// What `backend` could be.
const VALUES: [&str; 2] = ["tiny_solver", "factrs"];

fn is_former(value: &Value) -> bool {
    value.as_str().is_some_and(|v| VALUES.contains(&v))
}

/// Reads the `backend` of a `solver` table: one of its two values, ignored.
pub(crate) fn read<'de, D: Deserializer<'de>>(deserializer: D) -> Result<(), D::Error> {
    let value = Value::deserialize(deserializer)?;
    if is_former(&value) {
        return Ok(());
    }
    Err(D::Error::custom(format!(
        "`solver.backend` was removed: leave it out, there is one solver (got {value}; only the \
         values of 1.x, \"tiny_solver\" and \"factrs\", are read and ignored)"
    )))
}

/// Whether a `solver` table of `config` names `backend`, which every
/// configuration that 1.x wrote does.
pub(crate) fn is_in(config: &Value) -> bool {
    config.as_object().is_some_and(|fields| {
        fields.iter().any(|(key, value)| {
            (key == "solver" && value.get("backend").is_some_and(is_former)) || is_in(value)
        })
    })
}

/// Takes the `backend` of 1.x out of every `solver` table of a partial
/// configuration, and the table with it when it held nothing else. Another
/// value stays, for the configuration to refuse.
pub(crate) fn strip(fields: &mut Map<String, Value>) {
    for value in fields.values_mut() {
        if let Value::Object(table) = value {
            strip(table);
        }
    }
    if let Some(Value::Object(solver)) = fields.get_mut("solver")
        && solver.get("backend").is_some_and(is_former)
    {
        solver.remove("backend");
        if solver.is_empty() {
            fields.remove("solver");
        }
    }
}

/// Puts the default of 1.x into every `solver` table: the form in which a
/// configuration is digested, so that an unchanged one has the digest that a
/// run of 1.x recorded.
pub(crate) fn insert_default(config: &mut Value) {
    if let Value::Object(fields) = config {
        for (key, value) in fields {
            match value {
                Value::Object(solver) if key == "solver" => {
                    solver.insert("backend".into(), VALUES[0].into());
                }
                other => insert_default(other),
            }
        }
    }
}
