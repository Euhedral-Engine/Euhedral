use super::*;

#[test]
fn python_space_includes_the_information_separators_and_no_break_space() {
    for value in ['\u{1c}', '\u{85}', '\u{a0}', '\u{2007}', '\u{2028}', ' ', '\n'] {
        assert!(is_python_space(value), "{value:?}");
    }
    assert!(!is_python_space('a'));
}

#[test]
fn block_space_leaves_out_the_no_break_spaces_and_next_line() {
    for value in ['\u{a0}', '\u{2007}', '\u{202f}', '\u{85}'] {
        assert!(!is_block_space(value), "{value:?}");
    }
    for value in ['\u{1c}', '\u{2003}', '\u{3000}', '\n'] {
        assert!(is_block_space(value), "{value:?}");
    }
}

#[test]
fn a_held_prefix_is_the_longest_proper_one() {
    assert_eq!(held_tag_prefix("a</thi", "</think>"), 5);
    assert_eq!(held_tag_prefix("a</think", "</think>"), 7);
    assert_eq!(held_tag_prefix("a</think>", "</think>"), 0);
    assert_eq!(held_tag_prefix("é", "</think>"), 0);
}
