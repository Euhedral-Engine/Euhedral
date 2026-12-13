use std::collections::BTreeMap;

use serde_json::Value;

use super::error::MixedError;
use super::option::QuantOption;
use super::pretty::{Node, render};

/// The option chosen for each projection object, by object name; an object not listed keeps the base's. The file is
/// `{"objects": {"text/layers/0/mlp/down": "trellis-3.0", ...}}`, keys sorted.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Allocation {
    choices: BTreeMap<String, QuantOption>,
}

impl Allocation {
    /// An allocation of `choices`.
    pub fn new(choices: BTreeMap<String, QuantOption>) -> Allocation {
        Allocation { choices }
    }

    /// The choices, by object name in order.
    pub fn choices(&self) -> &BTreeMap<String, QuantOption> {
        &self.choices
    }

    /// The allocation in the text of a file; an unknown option key is refused naming it and its object.
    pub fn parse(text: &str) -> Result<Allocation, MixedError> {
        let root = parse_json(text)?;
        let objects = root
            .get("objects")
            .and_then(Value::as_object)
            .ok_or_else(|| MixedError::invalid("the allocation has no \"objects\" map"))?;
        let mut choices = BTreeMap::new();
        for (name, value) in objects {
            let key = value
                .as_str()
                .ok_or_else(|| MixedError::invalid(format!("object {name} has no option name")))?;
            let option =
                QuantOption::of(key).map_err(|failure| MixedError::invalid(format!("object {name}: {failure}")))?;
            choices.insert(name.clone(), option);
        }
        Ok(Allocation { choices })
    }

    /// The text of this allocation's file.
    pub fn render(&self) -> String {
        render(&self.node("objects"))
    }

    /// `{"<field>": {name: option}}` as a node, for the files that hold several allocations.
    pub(crate) fn node(&self, field: &str) -> Node {
        let objects = self
            .choices
            .iter()
            .map(|(name, option)| (name.clone(), Node::Text(option.key().to_string())))
            .collect();
        Node::Object(vec![(field.to_string(), Node::Object(objects))])
    }
}

pub(crate) fn parse_json(text: &str) -> Result<Value, MixedError> {
    serde_json::from_str(text).map_err(|failure| MixedError::invalid(format!("not JSON: {failure}")))
}

#[cfg(test)]
#[path = "../../tests/unit/mixed/allocation.rs"]
mod tests;
