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
mod tests {
    use super::*;

    const KINDS: [ProjectionKind; 10] = [
        ProjectionKind::GdnQueryKey,
        ProjectionKind::GdnValueZ,
        ProjectionKind::GdnOutput,
        ProjectionKind::GdnA,
        ProjectionKind::GdnB,
        ProjectionKind::AttentionQueryKey,
        ProjectionKind::AttentionGateValue,
        ProjectionKind::AttentionOutput,
        ProjectionKind::MlpGateUp,
        ProjectionKind::MlpDown,
    ];

    fn selected(mask: &str, layer: u32) -> Vec<ProjectionKind> {
        let mask = SingleTermMask::parse(mask).unwrap();
        KINDS.into_iter().filter(|kind| mask.selects(*kind, layer)).collect()
    }

    #[test]
    fn the_default_and_none_select_nothing() {
        assert!(SingleTermMask::default().is_empty());
        assert_eq!(SingleTermMask::parse("none").unwrap(), SingleTermMask::default());
        assert_eq!(selected("none", 3), []);
        assert!(!SingleTermMask::default().selects(ProjectionKind::MlpDown, 0));
    }

    #[test]
    fn a_mask_selects_exactly_the_kinds_and_layers_it_names() {
        use ProjectionKind::*;
        assert_eq!(selected("down", 3), [MlpDown]);
        assert_eq!(selected("gate_up+down", 0), [MlpGateUp, MlpDown]);
        assert_eq!(selected("mlp@22-63", 22), [MlpGateUp, MlpDown]);
        assert_eq!(selected("mlp@22-63", 63), [MlpGateUp, MlpDown]);
        assert_eq!(selected("mlp@22-63", 21), []);
        assert_eq!(selected("mlp@22-63", 64), []);
        assert_eq!(selected("gdn", 0), [GdnQueryKey, GdnValueZ, GdnOutput]);
        assert_eq!(
            selected("attn", 0),
            [AttentionQueryKey, AttentionGateValue, AttentionOutput]
        );
        assert_eq!(selected("gdn_ab", 0), [GdnA, GdnB]);
        assert_eq!(selected("all", 0), KINDS);
        assert_eq!(selected("all@43-63", 42), []);
        assert_eq!(selected("all@43-63", 43), KINDS);
        assert_eq!(selected("down@4-6", 7), []);
        assert_eq!(selected("down@0-1;gate_up@5-5", 5), [MlpGateUp]);
        assert_eq!(selected("down@0-1;gate_up@5-5", 1), [MlpDown]);
        assert_eq!(selected(" gate_up + down @ 2 - 3 ", 3), [MlpGateUp, MlpDown]);
    }

    #[test]
    fn a_mask_that_cannot_be_read_is_refused_with_the_part_at_fault() {
        for (text, part) in [
            ("dwon", "`dwon`"),
            ("down+", "is not a projection kind"),
            ("down@3", "`3`"),
            ("down@a-b", "`a-b`"),
            ("down@5-2", "ends before it starts"),
            ("down@", "not a layer range"),
            ("down@+1-3", "`+1-3`"),
            ("down@1-+3", "`1-+3`"),
            ("down@-1-3", "`-1-3`"),
            ("down;", "empty clause"),
            (";down", "empty clause"),
            ("down;;gate_up", "empty clause"),
            ("", "empty clause"),
        ] {
            let why = SingleTermMask::parse(text).unwrap_err();
            assert!(why.contains(part), "{text}: {why}");
        }
    }

    #[test]
    fn a_mask_is_checked_against_the_layer_count_and_the_linears_the_artifact_has() {
        use ProjectionKind::*;
        let linears: Vec<_> = (0..64)
            .flat_map(|layer| [(MlpGateUp, layer), (MlpDown, layer)])
            .collect();
        let mask = SingleTermMask::parse("mlp@22-63").unwrap();
        assert!(mask.validate(64, &linears).is_ok());
        let why = mask.validate(48, &linears).unwrap_err();
        assert!(
            why.contains("`mlp@22-63`") && why.contains("layer 63") && why.contains("48 layers"),
            "{why}"
        );
        let why = mask.validate(64, &[(MlpDown, 3), (GdnA, 30)]).unwrap_err();
        assert!(
            why.contains("`mlp@22-63`") && why.contains("selects none") && why.contains("2 NVFP4"),
            "{why}"
        );
        let why = mask.validate(64, &[]).unwrap_err();
        assert!(why.contains("selects none") && why.contains("0 NVFP4"), "{why}");
        let why = SingleTermMask::parse("down;gdn_ab")
            .unwrap()
            .validate(64, &linears)
            .unwrap_err();
        assert!(why.contains("the clause `gdn_ab`"), "{why}");
        assert!(
            SingleTermMask::parse("down")
                .unwrap()
                .validate(1, &[(MlpDown, 0)])
                .is_ok()
        );
        let why = SingleTermMask::parse("down@0-4294967295")
            .unwrap()
            .validate(64, &linears)
            .unwrap_err();
        assert!(why.contains("layer 4294967295") && why.contains("64 layers"), "{why}");
        assert!(SingleTermMask::default().validate(0, &[]).is_ok());
    }
}
