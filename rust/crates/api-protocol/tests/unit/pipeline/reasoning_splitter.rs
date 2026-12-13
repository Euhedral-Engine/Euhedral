use super::*;

fn reasoning_of(parts: &[Split]) -> String {
    parts
        .iter()
        .filter_map(|part| {
            if let Split::Reasoning(text) = part {
                Some(text.as_str())
            } else {
                None
            }
        })
        .collect()
}

fn answer_of(parts: &[Split]) -> String {
    parts
        .iter()
        .filter_map(|part| {
            if let Split::Answer(text) = part {
                Some(text.as_str())
            } else {
                None
            }
        })
        .collect()
}

/// Every way of cutting the output into two chunks splits it the same way.
#[test]
fn the_split_does_not_depend_on_chunk_boundaries() {
    let output = " \nFirst <b>step</b>, then </thin k.\n\n</think>\n\n Answer </think> stays.";
    for cut in 0..=output.len() {
        let mut splitter = ReasoningSplitter::new();
        let mut parts = Vec::new();
        splitter.accept(&output[..cut], &mut parts);
        splitter.accept(&output[cut..], &mut parts);
        splitter.finish(&mut parts);
        assert_eq!(reasoning_of(&parts), "First <b>step</b>, then </thin k.", "cut {cut}");
        assert_eq!(answer_of(&parts), "Answer </think> stays.", "cut {cut}");
        assert!(splitter.answering());
        let first_answer = parts.iter().position(|part| matches!(part, Split::Answer(_)));
        let last_reasoning = parts.iter().rposition(|part| matches!(part, Split::Reasoning(_)));
        assert!(
            last_reasoning < first_answer,
            "reasoning after the answer began, cut {cut}"
        );
    }
}

#[test]
fn reasoning_streams_as_it_arrives_and_holds_only_a_possible_tag() {
    let mut splitter = ReasoningSplitter::new();
    let mut parts = Vec::new();
    splitter.accept("Thinking about it", &mut parts);
    assert_eq!(parts, [Split::Reasoning("Thinking about it".to_string())]);
    splitter.accept(" more\n</thi", &mut parts);
    assert_eq!(
        parts,
        [
            Split::Reasoning("Thinking about it".to_string()),
            Split::Reasoning(" more".to_string())
        ]
    );
    splitter.accept("s is text", &mut parts);
    assert_eq!(reasoning_of(&parts), "Thinking about it more\n</this is text");
    assert!(!splitter.answering());
}

#[test]
fn reasoning_that_never_ends_is_trimmed_at_the_end() {
    let mut splitter = ReasoningSplitter::new();
    let mut parts = Vec::new();
    splitter.accept("Unfinished  \n", &mut parts);
    splitter.finish(&mut parts);
    assert_eq!(reasoning_of(&parts), "Unfinished");
    assert_eq!(answer_of(&parts), "");
}

#[test]
fn multi_byte_text_is_held_and_released_whole() {
    let mut splitter = ReasoningSplitter::new();
    let mut parts = Vec::new();
    splitter.accept("é😀 ", &mut parts);
    splitter.accept("</think>日本", &mut parts);
    assert_eq!(
        parts,
        [Split::Reasoning("é😀".to_string()), Split::Answer("日本".to_string())]
    );
}
