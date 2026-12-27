use super::*;

#[test]
fn wider_chunks_keep_the_original_short_tail_and_avoid_creating_one() {
    for (tokens, rows) in [
        (4096, vec![4096]),
        (4097, vec![4096, 1]),
        (7937, vec![7680, 257]),
        (7952, vec![7680, 272]),
        (7953, vec![7936, 17]),
        (8193, vec![7936, 256, 1]),
        (15873, vec![7936, 7680, 257]),
    ] {
        let chunks = prompt_chunks(tokens, 7936).unwrap();
        let mut start = 0;
        for (chunk, rows) in chunks.iter().zip(&rows) {
            assert_eq!(chunk.start, start);
            assert_eq!(chunk.rows, *rows);
            start += rows;
            assert_eq!(chunk.scores, start == tokens);
        }
        assert_eq!(chunks.len(), rows.len(), "prompt of {tokens} tokens");
        assert_eq!(start, tokens);
    }
}

#[test]
fn full_chunks_come_first_and_the_remainder_last() {
    let chunks = prompt_chunks(1100, 512).unwrap();
    let shape: Vec<_> = chunks.iter().map(|c| (c.start, c.rows)).collect();
    assert_eq!(shape, vec![(0, 512), (512, 512), (1024, 76)]);
}

#[test]
fn only_the_last_chunk_scores() {
    let chunks = prompt_chunks(1100, 512).unwrap();
    let scores: Vec<_> = chunks.iter().map(|c| c.scores).collect();
    assert_eq!(scores, vec![false, false, true]);
}

#[test]
fn a_prompt_of_whole_chunks_has_no_remainder_and_one_row_is_one_chunk() {
    assert_eq!(prompt_chunks(1024, 512).unwrap().len(), 2);
    assert_eq!(
        prompt_chunks(1, 512).unwrap(),
        vec![PromptChunk {
            start: 0,
            rows: 1,
            scores: true
        }]
    );
}

#[test]
fn the_chunks_cover_the_prompt_exactly_once() {
    let chunks = prompt_chunks(777, 100).unwrap();
    assert_eq!(chunks.iter().map(|c| c.rows).sum::<usize>(), 777);
    assert!(chunks.windows(2).all(|w| w[0].start + w[0].rows == w[1].start));
}

#[test]
fn an_empty_prompt_and_an_empty_chunk_are_refused() {
    assert!(prompt_chunks(0, 512).is_err());
    assert!(prompt_chunks(5, 0).is_err());
}
