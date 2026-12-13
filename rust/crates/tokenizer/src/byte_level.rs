/// The byte-level BPE alphabet: every byte has one visible character, and the vocabulary spells tokens in them.
///
/// Bytes that print as themselves (`!` to `~`, `¡` to `¬`, `®` to `ÿ`) map to their own code point; the other 68
/// bytes map, in order, to the code points from 256 up.
const FIRST_EXTRA: u32 = 256;
const BYTES: usize = 256;

fn is_visible(byte: usize) -> bool {
    matches!(byte, 33..=126 | 161..=172 | 174..=255)
}

/// The byte a vocabulary character stands for.
#[derive(Debug, Clone)]
pub(crate) struct ByteLevel {
    /// Indexed by code point; `None` for a character outside the alphabet.
    byte_by_code_point: Vec<Option<u8>>,
}

impl ByteLevel {
    pub(crate) fn new() -> ByteLevel {
        let extras = (0..BYTES).filter(|byte| !is_visible(*byte)).count();
        let mut byte_by_code_point = vec![None; FIRST_EXTRA as usize + extras];
        let mut next_extra = FIRST_EXTRA as usize;
        for byte in 0..BYTES {
            let code_point = if is_visible(byte) {
                byte
            } else {
                next_extra += 1;
                next_extra - 1
            };
            // Every index is below 256 + 68, and every byte is below 256.
            byte_by_code_point[code_point] = u8::try_from(byte).ok();
        }
        ByteLevel { byte_by_code_point }
    }

    pub(crate) fn byte(&self, character: char) -> Option<u8> {
        self.byte_by_code_point
            .get(usize::try_from(u32::from(character)).ok()?)
            .copied()
            .flatten()
    }

    /// The bytes of a vocabulary token, or `None` when a character of it is outside the alphabet.
    pub(crate) fn token_bytes(&self, token: &str) -> Option<Vec<u8>> {
        token.chars().map(|character| self.byte(character)).collect()
    }
}

#[cfg(test)]
#[path = "../tests/unit/byte_level.rs"]
mod tests;
