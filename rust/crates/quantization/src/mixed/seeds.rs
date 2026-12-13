use std::collections::BTreeMap;

use serde_json::Value;

use super::allocation::{Allocation, parse_json};
use super::error::MixedError;
use super::option::QuantOption;

/// Allocations to measure first, from the text of a file: `{"allocations": [{"objects": {"text/layers/0/mlp/down":
/// "trellis-3.0", ...}}, ...]}`, or one allocation file (`{"objects": {...}}`). An object an allocation does not name
/// keeps the base's option.
pub fn read_seeds(text: &str) -> Result<Vec<Allocation>, MixedError> {
    let root = parse_json(text)?;
    match root.get("allocations") {
        Some(Value::Array(nodes)) => nodes.iter().map(allocation).collect(),
        Some(_) => Err(MixedError::invalid("\"allocations\" is not a list")),
        None => Ok(vec![allocation(&root)?]),
    }
}

fn allocation(node: &Value) -> Result<Allocation, MixedError> {
    let objects = node
        .get("objects")
        .and_then(Value::as_object)
        .ok_or_else(|| MixedError::invalid("an allocation has no \"objects\" map"))?;
    let mut choices = BTreeMap::new();
    for (name, value) in objects {
        let key = value.as_str().unwrap_or_default();
        let option =
            QuantOption::of(key).map_err(|failure| MixedError::invalid(format!("object {name}: {failure}")))?;
        choices.insert(name.clone(), option);
    }
    Ok(Allocation::new(choices))
}

#[cfg(test)]
#[path = "../../tests/unit/mixed/seeds.rs"]
mod tests;
