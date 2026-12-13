use std::fmt::{self, Display, Formatter};

use thiserror::Error;

use crate::flash::tables::ComponentGroup;
use crate::format::{TensorDataType, WeightFormat, WeightLayout};

/// How many problems an error message lists.
const MAX_REPORTED: usize = 20;

/// One mismatch between an artifact's tables and the inventory its configuration implies. Every variant names the
/// object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InventoryProblem {
    Missing {
        name: String,
    },
    Extra {
        name: String,
    },
    Shape {
        name: String,
        found: Vec<u64>,
        expected: Vec<u64>,
    },
    DataType {
        name: String,
        found: TensorDataType,
        expected: TensorDataType,
    },
    Storage {
        name: String,
        found: (WeightFormat, WeightLayout),
        expected: (WeightFormat, WeightLayout),
    },
    Group {
        name: String,
        found: ComponentGroup,
        expected: ComponentGroup,
    },
    MissingBank {
        name: String,
    },
    ExtraBank {
        name: String,
    },
    /// A bank's layer, expert count, projections or record geometry differ from the expected.
    Bank {
        name: String,
        what: String,
    },
}

impl Display for InventoryProblem {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            InventoryProblem::Missing { name } => write!(f, "missing object {name}"),
            InventoryProblem::Extra { name } => write!(f, "unexpected object {name}"),
            InventoryProblem::Shape { name, found, expected } => {
                write!(f, "{name} has shape {found:?}, expected {expected:?}")
            }
            InventoryProblem::DataType { name, found, expected } => {
                write!(f, "{name} has data type {found:?}, expected {expected:?}")
            }
            InventoryProblem::Storage { name, found, expected } => {
                write!(
                    f,
                    "{name} is stored as {}/{}, expected {}/{}",
                    format_name(found.0),
                    layout_name(found.1),
                    format_name(expected.0),
                    layout_name(expected.1)
                )
            }
            InventoryProblem::Group { name, found, expected } => {
                write!(f, "{name} is in group {found:?}, expected {expected:?}")
            }
            InventoryProblem::MissingBank { name } => write!(f, "missing expert bank {name}"),
            InventoryProblem::ExtraBank { name } => write!(f, "unexpected expert bank {name}"),
            InventoryProblem::Bank { name, what } => write!(f, "{name} {what}"),
        }
    }
}

pub(crate) fn format_name(format: WeightFormat) -> String {
    format!("{format:?}")
}

pub(crate) fn layout_name(layout: WeightLayout) -> String {
    format!("{layout:?}")
}

/// The problems as an error message: the count, then the first few.
pub(crate) fn describe(problems: &[InventoryProblem]) -> String {
    let mut message = format!("artifact inventory is invalid ({} problems):", problems.len());
    for problem in problems.iter().take(MAX_REPORTED) {
        message.push_str("\n  ");
        message.push_str(&problem.to_string());
    }
    if problems.len() > MAX_REPORTED {
        message.push_str("\n  ...");
    }
    message
}

/// Why a region of an artifact was refused.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum EdrlError {
    /// The bytes ended before `what` was complete.
    #[error("artifact is truncated while reading {what}")]
    Truncated { what: &'static str },
    /// The first four bytes are not the EDRL magic.
    #[error("unsupported artifact magic {found:#010x}")]
    BadMagic { found: u32 },
    /// The container version is not the one the reader takes: version 2 for the dense reader (tensor descriptors carry a
    /// persistent weight layout), version 3 for the Flash-Next reader.
    #[error(
        "unsupported artifact version {found}: the dense reader takes version 2 and the Flash-Next reader version 3"
    )]
    UnsupportedVersion { found: u32 },
    /// A version 3 file names an architecture other than `qwen4_exp`.
    #[error("unsupported artifact architecture {found}: only qwen4_exp (1) is supported")]
    UnsupportedArchitecture { found: u32 },
    /// The tables do not hold the inventory the configuration implies.
    #[error("{}", describe(problems))]
    Inventory { problems: Vec<InventoryProblem> },
    /// A region is malformed: `what` is the first violated rule.
    #[error("{what}")]
    Invalid { what: String },
    /// A tensor descriptor names a format/layout/shape combination the engine cannot size.
    #[error("unsupported compact tensor '{name}': {reason}")]
    UnsupportedTensor { name: String, reason: String },
    /// A tensor's byte size does not match its shape, format and layout.
    #[error("compact tensor byte size does not match its shape, format, and layout: {name} was {bytes}")]
    SizeMismatch { name: String, bytes: u64 },
    /// Two tensor payloads share bytes.
    #[error("tensor data ranges overlap: {first} and {second}")]
    Overlap { first: String, second: String },
    /// Two tensors share a name.
    #[error("tensor name appears twice: {name}")]
    DuplicateName { name: String },
    /// The tokenizer section's footer names an unsupported version.
    #[error(
        "unsupported tokenizer section version {found}; running package-tokenizer on the artifact again replaces the section"
    )]
    TokenizerVersion { found: u32 },
    /// The tokenizer section's recorded CRC-32 differs from the body's.
    #[error("the tokenizer section fails its CRC-32")]
    TokenizerCrc,
}

impl EdrlError {
    pub(crate) fn invalid(what: impl Into<String>) -> Self {
        Self::Invalid { what: what.into() }
    }
}
