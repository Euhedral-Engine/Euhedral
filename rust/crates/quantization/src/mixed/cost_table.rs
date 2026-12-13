use std::collections::BTreeMap;

use euhedral_inference_edrl::{TensorEntry, WeightFormat};
use euhedral_inference_model::weights::trellis_logical;
use serde_json::Value;

use super::allocation::{Allocation, parse_json};
use super::error::MixedError;
use super::option::QuantOption;
use super::pretty::{Node, render};
use super::space::Sources;

/// The rows of the launch a prefill token is charged at.
pub const PREFILL_ROWS: u32 = 512;

/// The input and output features of a linear.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Shape {
    pub input: u32,
    pub output: u32,
}

/// One measurement: a launch of `option`'s linear of `shape` over `rows` rows. Ordered by input features, output
/// features, option, then rows, which is the order the table's file lists them in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Key {
    pub shape: Shape,
    pub option: QuantOption,
    pub rows: u32,
}

/// The features of the linear stored as `entry`: `[n, k]` for the row-split formats and, for trellis tiles,
/// `[k/16, n/16, w]`.
pub fn shape_of(entry: &TensorEntry) -> Result<Shape, MixedError> {
    let shape = entry.shape();
    let (input, output) = if entry.format() == WeightFormat::Trellis && shape.len() == 3 {
        let (n, k) = trellis_logical(shape)
            .ok_or_else(|| MixedError::invalid(format!("{} is not a trellis linear: shape {shape:?}", entry.name())))?;
        (k, n)
    } else if let [n, k] = shape {
        (*k, *n)
    } else {
        return Err(MixedError::invalid(format!(
            "{} is not a linear: shape rank {}",
            entry.name(),
            shape.len()
        )));
    };
    let narrow = |value: u64| {
        u32::try_from(value)
            .map_err(|_| MixedError::invalid(format!("{} has a feature count of {value}, too large", entry.name())))
    };
    Ok(Shape {
        input: narrow(input)?,
        output: narrow(output)?,
    })
}

/// The microseconds of one launch of a linear for each `(shape, option, rows)`, and the terms of a step that do not
/// depend on the allocation. The cost of an allocation is additive: the sum of its projections' launches plus the
/// fixed term.
///
/// The file is `{"fixed": {"prefillMicrosPerToken": x, "stepMicros": {"4": y}}, "entries": [{"in": k, "out": n,
/// "option": "trellis-3.0", "rows": 4, "micros": z}, ...]}`.
#[derive(Debug, Clone, PartialEq)]
pub struct CostTable {
    micros: BTreeMap<Key, f64>,
    fixed_prefill_micros_per_token: f64,
    fixed_step_micros: BTreeMap<u32, f64>,
}

impl CostTable {
    /// A table of `micros`; `fixed_prefill_micros_per_token` is added to a prefill token's cost and
    /// `fixed_step_micros` (by rows, absent meaning 0) to a verification step's.
    pub fn new(
        micros: BTreeMap<Key, f64>,
        fixed_prefill_micros_per_token: f64,
        fixed_step_micros: BTreeMap<u32, f64>,
    ) -> CostTable {
        CostTable {
            micros,
            fixed_prefill_micros_per_token,
            fixed_step_micros,
        }
    }

    /// This table with the fixed terms replaced, as measured end to end.
    pub fn with_fixed(&self, prefill_per_token: f64, step_by_rows: BTreeMap<u32, f64>) -> CostTable {
        CostTable::new(self.micros.clone(), prefill_per_token, step_by_rows)
    }

    /// The microseconds of one launch of `key`; the refusal names it when it was not measured.
    pub fn micros(&self, key: Key) -> Result<f64, MixedError> {
        self.micros.get(&key).copied().ok_or_else(|| {
            MixedError::invalid(format!(
                "no measured cost for {} at {} x {} with {} rows",
                key.option.key(),
                key.shape.input,
                key.shape.output,
                key.rows
            ))
        })
    }

    /// The prefill cost of a token under `allocation`: each projection's launch at [`PREFILL_ROWS`] rows over the
    /// rows, plus the fixed term.
    pub fn prefill_micros_per_token(&self, sources: &dyn Sources, allocation: &Allocation) -> Result<f64, MixedError> {
        let mut sum = 0.0;
        for name in sources.projections() {
            sum += self.micros(key(sources, allocation, name, PREFILL_ROWS)?)?;
        }
        Ok(sum / f64::from(PREFILL_ROWS) + self.fixed_prefill_micros_per_token)
    }

    /// The cost of a `rows`-row step under `allocation`: each projection's launch at `rows`, plus the fixed term of
    /// that row count.
    pub fn verify_micros(&self, sources: &dyn Sources, allocation: &Allocation, rows: u32) -> Result<f64, MixedError> {
        let mut sum = 0.0;
        for name in sources.projections() {
            sum += self.micros(key(sources, allocation, name, rows)?)?;
        }
        Ok(sum + self.fixed_step_micros.get(&rows).copied().unwrap_or(0.0))
    }

    /// The table in the text of a file.
    pub fn parse(text: &str) -> Result<CostTable, MixedError> {
        let root = parse_json(text)?;
        let entries = root
            .get("entries")
            .and_then(Value::as_array)
            .ok_or_else(|| MixedError::invalid("the cost table has no \"entries\""))?;
        let mut micros = BTreeMap::new();
        for entry in entries {
            let option = entry
                .get("option")
                .and_then(Value::as_str)
                .ok_or_else(|| MixedError::invalid("a cost entry has no option"))?;
            let key = Key {
                shape: Shape {
                    input: count(entry, "in")?,
                    output: count(entry, "out")?,
                },
                option: QuantOption::of(option)?,
                rows: count(entry, "rows")?,
            };
            let value = entry
                .get("micros")
                .and_then(number)
                .ok_or_else(|| MixedError::invalid("a cost entry has no micros"))?;
            micros.insert(key, value);
        }
        let mut prefill = 0.0;
        let mut step = BTreeMap::new();
        if let Some(fixed) = root.get("fixed") {
            if let Some(value) = fixed.get("prefillMicrosPerToken") {
                prefill = number(value).ok_or_else(|| MixedError::invalid("the fixed prefill cost is not a number"))?;
            }
            if let Some(steps) = fixed.get("stepMicros").and_then(Value::as_object) {
                for (rows, value) in steps {
                    let rows = rows
                        .parse::<u32>()
                        .map_err(|_| MixedError::invalid(format!("the step cost has the row count '{rows}'")))?;
                    let micros = number(value)
                        .ok_or_else(|| MixedError::invalid(format!("the step cost of {rows} rows is not a number")))?;
                    step.insert(rows, micros);
                }
            }
        }
        Ok(CostTable::new(micros, prefill, step))
    }

    /// The text of this table's file, entries in a stable order.
    pub fn render(&self) -> String {
        let steps = self
            .fixed_step_micros
            .iter()
            .map(|(rows, value)| (rows.to_string(), Node::Float(*value)))
            .collect();
        let fixed = Node::Object(vec![
            (
                "prefillMicrosPerToken".to_string(),
                Node::Float(self.fixed_prefill_micros_per_token),
            ),
            ("stepMicros".to_string(), Node::Object(steps)),
        ]);
        let entries = self
            .micros
            .iter()
            .map(|(key, value)| {
                Node::Object(vec![
                    ("in".to_string(), Node::Int(i64::from(key.shape.input))),
                    ("out".to_string(), Node::Int(i64::from(key.shape.output))),
                    ("option".to_string(), Node::Text(key.option.key().to_string())),
                    ("rows".to_string(), Node::Int(i64::from(key.rows))),
                    ("micros".to_string(), Node::Float(*value)),
                ])
            })
            .collect();
        render(&Node::Object(vec![
            ("fixed".to_string(), fixed),
            ("entries".to_string(), Node::Array(entries)),
        ]))
    }
}

/// A number of the file: a JSON number, or the text `NaN`, `Infinity` or `-Infinity` that the writer gives a value
/// JSON has no number for.
fn number(value: &Value) -> Option<f64> {
    match value.as_str() {
        Some("NaN") => Some(f64::NAN),
        Some("Infinity") => Some(f64::INFINITY),
        Some("-Infinity") => Some(f64::NEG_INFINITY),
        Some(_) => None,
        None => value.as_f64(),
    }
}

fn count(entry: &Value, field: &str) -> Result<u32, MixedError> {
    entry
        .get(field)
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
        .ok_or_else(|| MixedError::invalid(format!("a cost entry has no valid \"{field}\"")))
}

fn key(sources: &dyn Sources, allocation: &Allocation, name: &str, rows: u32) -> Result<Key, MixedError> {
    let option = allocation
        .choices()
        .get(name)
        .copied()
        .unwrap_or_else(|| sources.base());
    Ok(Key {
        shape: sources.shape(option, name)?,
        option,
        rows,
    })
}

#[cfg(test)]
#[path = "../../tests/unit/mixed/cost_table.rs"]
mod tests;
