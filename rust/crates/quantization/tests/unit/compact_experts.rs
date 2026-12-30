#![allow(
    clippy::disallowed_methods,
    reason = "the test thread creates and inspects its own temporary artifacts"
)]

use std::fs;

use super::*;

#[test]
fn nibble_tiles_recover_dictionary_and_literal_scales_in_order() {
    let raw: Vec<_> = (0..2 * SCALE_TILE).map(|index| (index % 31) as u8).collect();
    let (_, lookup) = alphabet(&raw).unwrap();
    let mut encoded = Vec::new();
    encode_plane(&raw, &mut encoded).unwrap();
    assert_eq!(encoded.len(), encoded_len(&raw, &lookup));
    let restarts = ALPHABET + raw.len() / 2;
    let literals = restarts + 12;
    for (tile, expectation) in raw.as_chunks::<SCALE_TILE>().0.iter().enumerate() {
        let at = restarts + 4 * tile;
        let mut next = u32::from_le_bytes(encoded[at..at + 4].try_into().unwrap()) as usize;
        let end = u32::from_le_bytes(encoded[at + 4..at + 8].try_into().unwrap()) as usize;
        for (index, &scale) in expectation.iter().enumerate() {
            let byte = encoded[ALPHABET + tile * SCALE_TILE / 2 + index / 2];
            let code = usize::from((byte >> ((index & 1) * 4)) & 15);
            let decoded = if code < ALPHABET {
                encoded[code]
            } else {
                let literal = encoded[literals + next];
                next += 1;
                literal
            };
            assert_eq!(decoded, scale);
        }
        assert_eq!(next, end);
    }
}

#[test]
fn reserved_fp8_values_are_refused_before_encoding() {
    let mut raw = vec![0; SCALE_TILE];
    raw[1] = 127;
    assert!(encode_plane(&raw, &mut Vec::new()).is_err());
}

#[cfg(unix)]
#[test]
fn a_served_destination_alias_is_refused_before_the_source_is_decoded() {
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("source.edrl");
    let served = directory.path().join("served.bank");
    let alias = directory.path().join("alias.bank");
    fs::write(&source, b"malformed source").unwrap();
    fs::write(&served, b"served bytes").unwrap();
    fs::hard_link(&served, &alias).unwrap();
    let _guard = ArtifactGuard::hold(&served).unwrap();
    let error = export(&source, &alias).unwrap_err();
    assert!(error.to_string().contains("held by a running engine"));
    assert_eq!(fs::read(&served).unwrap(), b"served bytes");
}

#[test]
fn an_existing_destination_is_refused_before_the_source_is_decoded() {
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("source.edrl");
    let destination = directory.path().join("existing.bank");
    fs::write(&source, b"malformed source").unwrap();
    fs::write(&destination, b"already here").unwrap();
    let error = export(&source, &destination).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(fs::read(&destination).unwrap(), b"already here");
}

#[test]
fn a_destination_created_during_conversion_survives_publication() {
    let directory = tempfile::tempdir().unwrap();
    let destination = directory.path().join("claimed-late.bank");
    let mut pending = tempfile::NamedTempFile::new_in(directory.path()).unwrap();
    let partial = pending.path().to_owned();
    pending.write_all(b"completed companion").unwrap();

    fs::write(&destination, b"created during conversion").unwrap();
    let failure = publish(pending, &destination).unwrap_err();
    assert_eq!(failure.kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(fs::read(&destination).unwrap(), b"created during conversion");
    assert!(!partial.exists());
}
