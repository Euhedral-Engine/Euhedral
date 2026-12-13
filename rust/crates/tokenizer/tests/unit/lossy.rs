use super::*;

/// Expected text for each input, as printed by the JDK (`new String(bytes, UTF_8)`, Java 25) in jshell.
const JDK: &[(&[u8], &str)] = &[
    (&[0xed, 0xa0, 0x80], "\u{fffd}"),
    (&[0xed, 0xa0, 0x41], "\u{fffd}A"),
    (&[0xed, 0xa0], "\u{fffd}"),
    (&[0xed, 0xbf, 0xbf], "\u{fffd}"),
    (&[0xed, 0xa0, 0x80, 0x80], "\u{fffd}\u{fffd}"),
    (&[0xed, 0x9f, 0xbf], "\u{d7ff}"),
    (&[0xc0, 0x80], "\u{fffd}\u{fffd}"),
    (&[0xc1, 0xbf], "\u{fffd}\u{fffd}"),
    (&[0xe0, 0x80, 0x80], "\u{fffd}\u{fffd}\u{fffd}"),
    (&[0xe0, 0x9f, 0x80], "\u{fffd}\u{fffd}\u{fffd}"),
    (&[0xf0, 0x80, 0x80, 0x80], "\u{fffd}\u{fffd}\u{fffd}\u{fffd}"),
    (&[0xf0, 0x8f, 0xbf, 0xbf], "\u{fffd}\u{fffd}\u{fffd}\u{fffd}"),
    (&[0xf4, 0x90, 0x80, 0x80], "\u{fffd}\u{fffd}\u{fffd}\u{fffd}"),
    (&[0xf5, 0x80], "\u{fffd}\u{fffd}"),
    (
        &[0xf8, 0x80, 0x80, 0x80, 0x80],
        "\u{fffd}\u{fffd}\u{fffd}\u{fffd}\u{fffd}",
    ),
    (&[0x80], "\u{fffd}"),
    (&[0xff], "\u{fffd}"),
    (&[0xe2, 0x82], "\u{fffd}"),
    (&[0xe2, 0x82, 0x41], "\u{fffd}A"),
    (&[0xf0, 0x9f, 0x98], "\u{fffd}"),
    (&[0xf0, 0x9f, 0x98, 0x41], "\u{fffd}A"),
    (&[0xf0, 0x9f, 0x41], "\u{fffd}A"),
    (&[0xf0, 0x9f, 0x98, 0x80], "\u{1f600}"),
    (&[], ""),
];

#[test]
fn matches_the_jdk_on_the_malformed_classes() {
    for (bytes, expected) in JDK {
        assert_eq!(decode_lossy(bytes), *expected, "{bytes:02x?}");
    }
}

#[test]
fn valid_text_passes_through() {
    assert_eq!(decode_lossy("héllo €😀".as_bytes()), "héllo €😀");
}
