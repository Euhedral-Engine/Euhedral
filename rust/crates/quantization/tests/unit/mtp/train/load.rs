use super::*;

#[test]
fn a_bf16_widens_to_the_float_with_the_same_top_half() {
    // 1.0f32 is 0x3f80_0000, -2.5f32 is 0xc020_0000.
    let bf16 = [0x80, 0x3f, 0x20, 0xc0, 0x00, 0x00];
    let floats: Vec<f32> = widen(&bf16)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect();
    assert_eq!(floats, [1.0, -2.5, 0.0]);
    assert!(widen(&[0x80]).is_empty());
}

fn entry(id: &str, token: u64) -> Entry {
    Entry {
        id: id.to_owned(),
        token,
        row: 0,
        length: 5,
        prompt: 2,
        sampled: false,
    }
}

#[test]
fn a_digest_tells_where_one_part_ends_and_the_next_begins() {
    let of = |parts: &[&[u8]]| {
        let mut digest = Digest::new();
        parts.iter().for_each(|part| digest.part(part));
        digest.hex()
    };
    assert_eq!(of(&[b"ab", b"c"]), of(&[b"ab", b"c"]));
    assert_ne!(of(&[b"ab", b"c"]), of(&[b"a", b"bc"]));
    assert_eq!(of(&[]).len(), 64);
}

#[test]
fn a_corpus_digest_changes_with_any_of_its_content_and_with_nothing_else() {
    let entries = [entry("a", 0), entry("b", 5)];
    let base = corpus_digest(&entries, &[1, 0, 0, 0], &[2, 0, 0, 0], 80);
    assert_eq!(base, corpus_digest(&entries, &[1, 0, 0, 0], &[2, 0, 0, 0], 80));
    let mut moved = entries.clone();
    moved[1].token = 6;
    let mut renamed = entries.clone();
    renamed[0].id = "c".to_owned();
    let mut sampled = entries.clone();
    sampled[0].sampled = true;
    for (name, other) in [
        (
            "an entry's start",
            corpus_digest(&moved, &[1, 0, 0, 0], &[2, 0, 0, 0], 80),
        ),
        (
            "an entry's id",
            corpus_digest(&renamed, &[1, 0, 0, 0], &[2, 0, 0, 0], 80),
        ),
        (
            "an entry's sampling",
            corpus_digest(&sampled, &[1, 0, 0, 0], &[2, 0, 0, 0], 80),
        ),
        ("a token", corpus_digest(&entries, &[3, 0, 0, 0], &[2, 0, 0, 0], 80)),
        ("a label", corpus_digest(&entries, &[1, 0, 0, 0], &[3, 0, 0, 0], 80)),
        (
            "the hidden rows",
            corpus_digest(&entries, &[1, 0, 0, 0], &[2, 0, 0, 0], 96),
        ),
        (
            "an entry fewer",
            corpus_digest(&entries[..1], &[1, 0, 0, 0], &[2, 0, 0, 0], 80),
        ),
    ] {
        assert_ne!(base, other, "{name}");
    }
}

#[test]
fn the_artifact_layout_aligns_to_256_bytes() {
    assert_eq!([align(0), align(1), align(256), align(257)], [0, 256, 256, 512]);
}
