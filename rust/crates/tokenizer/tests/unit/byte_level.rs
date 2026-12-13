use super::*;

#[test]
fn the_alphabet_matches_the_gpt2_table() {
    let alphabet = ByteLevel::new();
    assert_eq!(alphabet.byte('!'), Some(33));
    assert_eq!(alphabet.byte('~'), Some(126));
    assert_eq!(alphabet.byte('¡'), Some(161));
    assert_eq!(alphabet.byte('ÿ'), Some(255));
    // The first non-visible byte, 0, is the first extra; space (32) is the 33rd: `Ġ`, U+0120.
    assert_eq!(alphabet.byte('\u{100}'), Some(0));
    assert_eq!(alphabet.byte('Ġ'), Some(32));
    assert_eq!(alphabet.byte('Ċ'), Some(10));
    assert_eq!(alphabet.byte('\u{143}'), Some(173));
    assert_eq!(alphabet.byte('\u{144}'), None);
    assert_eq!(alphabet.byte('a'), Some(97));
    assert_eq!(alphabet.byte('€'), None);
}

#[test]
fn every_byte_has_one_character() {
    let alphabet = ByteLevel::new();
    let mut seen = [false; BYTES];
    for code_point in 0..alphabet.byte_by_code_point.len() as u32 {
        if let Some(byte) = char::from_u32(code_point).and_then(|character| alphabet.byte(character)) {
            assert!(!seen[usize::from(byte)]);
            seen[usize::from(byte)] = true;
        }
    }
    assert!(seen.iter().all(|present| *present));
}

#[test]
fn token_bytes_spells_multibyte_tokens() {
    let alphabet = ByteLevel::new();
    // `ðŁĺĢ` is the byte-level spelling of the emoji U+1F600.
    assert_eq!(alphabet.token_bytes("ðŁĺĢ"), Some("😀".as_bytes().to_vec()));
    assert_eq!(alphabet.token_bytes("a€"), None);
}
