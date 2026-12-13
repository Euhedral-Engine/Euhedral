use super::*;

fn filter(stops: &[&str]) -> StopSequenceFilter {
    let stops: Vec<String> = stops.iter().map(|stop| (*stop).to_string()).collect();
    StopSequenceFilter::new(&stops)
}

#[test]
fn passes_text_through_without_stops() {
    let mut filter = filter(&[]);
    assert_eq!(filter.accept("abc"), "abc");
    assert_eq!(filter.finish(), "");
    assert!(!filter.matched());
}

#[test]
fn holds_back_a_possible_stop_prefix_until_it_resolves() {
    let mut filter = filter(&["END"]);
    assert_eq!(filter.accept("hello E"), "hello ");
    assert_eq!(filter.accept("N"), "");
    assert_eq!(filter.accept("x"), "ENx", "a broken prefix is released");
    assert!(!filter.matched());
}

#[test]
fn match_spanning_chunks_truncates_at_the_stop() {
    let mut filter = filter(&["END"]);
    assert_eq!(filter.accept("a E"), "a ");
    assert_eq!(filter.accept("ND tail"), "");
    assert!(filter.matched());
    assert_eq!(filter.matched_stop(), Some("END"));
    assert_eq!(filter.accept("more"), "", "nothing is emitted after a match");
    assert_eq!(filter.finish(), "");
}

#[test]
fn earliest_of_several_stops_wins() {
    let mut filter = filter(&["zz", "\n\n"]);
    assert_eq!(filter.accept("one\n\ntwo zz"), "one");
    assert!(filter.matched());
    assert_eq!(filter.matched_stop(), Some("\n\n"));
}

#[test]
fn finish_releases_held_text() {
    let mut filter = filter(&["STOP"]);
    assert_eq!(filter.accept("xST"), "x");
    assert_eq!(filter.finish(), "ST");
}

#[test]
fn the_longest_of_the_stops_matching_at_the_earliest_position_is_reported() {
    let mut filter = filter(&["ab", "abc"]);
    assert_eq!(filter.accept("xabc"), "x");
    assert_eq!(filter.matched_stop(), Some("abc"));
}

#[test]
fn a_stop_with_multi_byte_characters_is_held_at_character_boundaries() {
    let mut filter = filter(&["日本語"]);
    assert_eq!(filter.accept("a日"), "a");
    assert_eq!(filter.accept("本"), "");
    assert_eq!(filter.accept("x"), "日本x");
    let mut filter = self::filter(&["日本語"]);
    assert_eq!(filter.accept("日本語!"), "");
    assert!(filter.matched());
}

#[test]
fn a_shorter_stop_waits_for_a_longer_one_that_starts_at_the_same_place() {
    let mut cut = filter(&["abc", "ab"]);
    assert_eq!(cut.accept("xab"), "x");
    assert!(!cut.matched());
    assert_eq!(cut.accept("c"), "");
    assert_eq!(cut.matched_stop(), Some("abc"));
    let mut broken = filter(&["abc", "ab"]);
    assert_eq!(broken.accept("xab"), "x");
    assert_eq!(broken.accept("y"), "");
    assert_eq!(broken.matched_stop(), Some("ab"));
}

#[test]
fn a_stop_waits_for_a_longer_one_that_starts_earlier() {
    let mut whole = filter(&["abcd", "c"]);
    assert_eq!(whole.accept("abcd"), "");
    assert_eq!(whole.matched_stop(), Some("abcd"));
    let mut cut = filter(&["abcd", "c"]);
    assert_eq!(cut.accept("abc"), "");
    assert!(!cut.matched());
    assert_eq!(cut.accept("d"), "");
    assert_eq!(cut.matched_stop(), Some("abcd"));
    let mut broken = filter(&["abcd", "c"]);
    assert_eq!(broken.accept("abc"), "");
    assert_eq!(broken.accept("x"), "ab");
    assert_eq!(broken.matched_stop(), Some("c"));
}

#[test]
fn a_stop_prefix_that_never_completes_is_released_at_finish() {
    let mut filter = filter(&["abcd", "c"]);
    assert_eq!(filter.accept("xab"), "x");
    assert_eq!(filter.finish(), "ab");
    assert!(!filter.matched());
}

#[test]
fn a_complete_stop_still_waiting_is_decided_at_finish() {
    let mut filter = filter(&["abcd", "c"]);
    assert_eq!(filter.accept("xabc"), "x");
    assert_eq!(filter.finish(), "ab");
    assert_eq!(filter.matched_stop(), Some("c"));
}

/// Feeds the chunks, checking after each that the hold is shorter than the longest stop; returns the emitted
/// text, the matched stop and whether it matched.
fn feed(stops: &[&str], chunks: &[&str]) -> (String, Option<String>) {
    let mut filter = filter(stops);
    let longest = stops.iter().map(|stop| stop.len()).max().unwrap();
    let mut emitted = String::new();
    for chunk in chunks {
        emitted.push_str(&filter.accept(chunk));
        assert!(
            filter.pending.len() < longest,
            "held {:?} for {stops:?}",
            filter.pending
        );
    }
    emitted.push_str(&filter.finish());
    (emitted, filter.matched_stop().map(str::to_string))
}

#[test]
fn the_hold_never_exceeds_the_longest_stop() {
    let mut filter = filter(&["abcd", "c", "xyz"]);
    for chunk in ["ab", "ab", "a", "xy", "xy", "ab", "x"] {
        filter.accept(chunk);
        assert!(!filter.matched(), "{chunk:?} completed a stop");
        assert!(filter.pending.len() < 4, "held {:?}", filter.pending);
    }
}

#[test]
fn every_cut_gives_the_same_result_and_a_bounded_hold() {
    let sets: [&[&str]; 5] = [&["abc", "ab"], &["ab", "abc"], &["abcd", "c"], &["bc", "abcd"], &["aa"]];
    let inputs = ["xabc", "xaby", "abcd", "abcx", "aaa", "xaaab", "ababcab", "abab"];
    for stops in sets {
        for input in inputs {
            let whole = feed(stops, &[input]);
            let bounds: Vec<usize> = input
                .char_indices()
                .map(|(index, _)| index)
                .chain([input.len()])
                .collect();
            for &first in &bounds {
                for &second in bounds.iter().filter(|&&index| index >= first) {
                    let chunks = [&input[..first], &input[first..second], &input[second..]];
                    assert_eq!(
                        feed(stops, &chunks),
                        whole,
                        "{stops:?} on {input:?}, cuts {first}, {second}"
                    );
                }
            }
        }
    }
}
