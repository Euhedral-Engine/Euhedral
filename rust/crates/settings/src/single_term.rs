//! `kernels.nvfp4-single-term`: which NVFP4 linears of a prompt quantize their activations to one term instead of two.
//!
//! A mask is `none` (nothing: the default) or clauses separated by `;`. A clause is `kinds` or `kinds@first-last`:
//! `kinds` joins kind names with `+`, and `first-last` is an inclusive range of decoder layers (every layer when
//! absent). The kind names are `gdn_qk`, `gdn_vz`, `gdn_out`, `gdn_ab`, `attn_qk`, `attn_gv`, `attn_out`, `gate_up`
//! and `down`; `gdn`, `attn` and `mlp` stand for the kinds of that group (`gdn_ab`, the two small gating projections, is
//! outside `gdn`), and `all` for every kind. A linear is selected when a clause names its kind and holds its layer.
//! The mask is a function of a linear's kind and layer alone.

/// A decoder layer's NVFP4 projection, the unit a mask selects by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectionKind {
    GdnQueryKey,
    GdnValueZ,
    GdnOutput,
    GdnA,
    GdnB,
    AttentionQueryKey,
    AttentionGateValue,
    AttentionOutput,
    MlpGateUp,
    MlpDown,
}

impl ProjectionKind {
    const fn bit(self) -> u16 {
        1 << self as u16
    }
}

const GDN: u16 = ProjectionKind::GdnQueryKey.bit() | ProjectionKind::GdnValueZ.bit() | ProjectionKind::GdnOutput.bit();
const ATTENTION: u16 = ProjectionKind::AttentionQueryKey.bit()
    | ProjectionKind::AttentionGateValue.bit()
    | ProjectionKind::AttentionOutput.bit();
const MLP: u16 = ProjectionKind::MlpGateUp.bit() | ProjectionKind::MlpDown.bit();

const TOKENS: [(&str, u16); 13] = [
    ("gdn_qk", ProjectionKind::GdnQueryKey.bit()),
    ("gdn_vz", ProjectionKind::GdnValueZ.bit()),
    ("gdn_out", ProjectionKind::GdnOutput.bit()),
    ("gdn_ab", ProjectionKind::GdnA.bit() | ProjectionKind::GdnB.bit()),
    ("attn_qk", ProjectionKind::AttentionQueryKey.bit()),
    ("attn_gv", ProjectionKind::AttentionGateValue.bit()),
    ("attn_out", ProjectionKind::AttentionOutput.bit()),
    ("gate_up", ProjectionKind::MlpGateUp.bit()),
    ("down", ProjectionKind::MlpDown.bit()),
    ("gdn", GDN),
    ("attn", ATTENTION),
    ("mlp", MLP),
    (
        "all",
        GDN | ATTENTION | MLP | ProjectionKind::GdnA.bit() | ProjectionKind::GdnB.bit(),
    ),
];

#[derive(Clone, Debug, PartialEq, Eq)]
struct Clause {
    kinds: u16,
    /// The inclusive layer range, or `None` for every layer.
    layers: Option<(u32, u32)>,
    /// The clause as written.
    text: String,
}

impl Clause {
    fn holds(&self, layer: u32) -> bool {
        self.layers.is_none_or(|(first, last)| (first..=last).contains(&layer))
    }
}

/// The linears that run single-term. Immutable once built; safe to share. The default selects nothing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SingleTermMask {
    clauses: Vec<Clause>,
    text: String,
}

impl SingleTermMask {
    /// The mask `text` spells. Refuses an empty clause, an unknown kind, a malformed range and a range that ends
    /// before it starts, naming the part at fault.
    pub fn parse(text: &str) -> Result<SingleTermMask, String> {
        let text = text.trim();
        if text == "none" {
            return Ok(SingleTermMask::default());
        }
        let mut clauses = Vec::new();
        for clause in text.split(';').map(str::trim) {
            if clause.is_empty() {
                return Err(format!("`{text}` has an empty clause; write `none` to select nothing"));
            }
            let (kinds, range) = clause.split_once('@').unwrap_or((clause, ""));
            let layers = if clause.contains('@') {
                let malformed = || format!("`{range}` in `{clause}` is not a layer range `first-last`");
                let (first, last) = range.split_once('-').ok_or_else(malformed)?;
                let number = |part: &str| {
                    let digits = part.trim();
                    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
                        return Err(malformed());
                    }
                    digits.parse::<u32>().map_err(|_| malformed())
                };
                let (first, last) = (number(first)?, number(last)?);
                if first > last {
                    return Err(format!("the layer range `{range}` in `{clause}` ends before it starts"));
                }
                Some((first, last))
            } else {
                None
            };
            let mut bits = 0;
            for name in kinds.split('+').map(str::trim) {
                let (_, bit) = TOKENS
                    .iter()
                    .find(|(token, _)| *token == name)
                    .ok_or_else(|| format!("`{name}` in `{clause}` is not a projection kind"))?;
                bits |= bit;
            }
            clauses.push(Clause {
                kinds: bits,
                layers,
                text: clause.to_owned(),
            });
        }
        Ok(SingleTermMask {
            clauses,
            text: text.to_owned(),
        })
    }

    /// Whether the mask selects nothing.
    pub fn is_empty(&self) -> bool {
        self.clauses.is_empty()
    }

    /// The mask as written (empty for the default).
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Checks the mask against the model it will run on: every layer range ends below `layers`, and every clause
    /// selects at least one of `linears`, the (kind, layer) of each NVFP4 decoder linear of the artifact. The refusal
    /// names the value, the clause and what the artifact has.
    pub fn validate(&self, layers: usize, linears: &[(ProjectionKind, u32)]) -> Result<(), String> {
        for clause in &self.clauses {
            if let Some((_, last)) = clause.layers
                && last as usize >= layers
            {
                return Err(format!(
                    "kernels.nvfp4-single-term is `{}`: layer {last} is beyond the model's {layers} layers (0 to {})",
                    self.text,
                    layers.saturating_sub(1)
                ));
            }
            if !linears
                .iter()
                .any(|(kind, layer)| clause.kinds & kind.bit() != 0 && clause.holds(*layer))
            {
                return Err(format!(
                    "kernels.nvfp4-single-term is `{}`: the clause `{}` selects none of the artifact's {} NVFP4 decoder \
                     linears (the setting applies to NVFP4 decoder linears only)",
                    self.text,
                    clause.text,
                    linears.len()
                ));
            }
        }
        Ok(())
    }

    /// Whether the projection `kind` of decoder layer `layer` runs single-term.
    pub fn selects(&self, kind: ProjectionKind, layer: u32) -> bool {
        self.clauses
            .iter()
            .any(|clause| clause.kinds & kind.bit() != 0 && clause.holds(layer))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "a test: a failed unwrap is the failure")]
#[path = "../tests/unit/single_term.rs"]
mod tests;
