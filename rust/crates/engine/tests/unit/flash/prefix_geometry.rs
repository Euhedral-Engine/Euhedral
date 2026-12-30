use super::*;

fn spec(max_tokens: u32) -> SequenceSpec {
    SequenceSpec {
        layers: vec![
            LayerSizes::Attention,
            LayerSizes::GatedDeltaNet {
                history_bytes: 384,
                recurrent_bytes: 512,
            },
            LayerSizes::Attention,
        ],
        max_tokens,
        ple_history_bytes: 512,
    }
}

#[test]
fn a_checkpoint_uses_the_natural_chunk_and_leaves_a_suffix() {
    for rows in [2048, 4096, 7936] {
        let geometry = Geometry::new(&spec(rows + 1), rows, 256, KvFormat::Nvfp4, 2).unwrap();
        assert_eq!(geometry.rows, rows);
        assert_eq!(
            geometry
                .spans
                .iter()
                .filter(|span| matches!(span.region, Region::Key(..)))
                .count() as u64,
            2 * u64::from(rows).div_ceil(PAGE_TOKENS)
        );
        assert!(Geometry::new(&spec(rows), rows, 256, KvFormat::Nvfp4, 2).is_err());
    }
}

#[test]
fn a_partial_tail_and_page_use_only_rows_inside_the_checkpoint() {
    let geometry = Geometry::new(&spec(1024), 259, 256, KvFormat::Fp8, 2).unwrap();
    let span = |region| geometry.spans.iter().find(|span| span.region == region).unwrap().bytes;
    assert_eq!(span(Region::QsaTail(0)), QsaBuffers::TAIL_BYTES);
    assert_eq!(span(Region::QsaTail(2)), QsaBuffers::TAIL_BYTES);
    assert_eq!(span(Region::Key(1, 1)), 3 * 272);
    assert_eq!(span(Region::Value(1, 1)), 3 * 272);
    assert!(
        geometry
            .spans
            .windows(2)
            .all(|pair| pair[0].offset + pair[0].bytes <= pair[1].offset)
    );
    assert!(geometry.charges().unwrap().device >= geometry.spans.iter().map(|span| span.bytes).sum());
}

#[test]
fn only_the_capturing_server_matches_the_exact_confirmed_token_prefix() {
    let mut key = Key {
        tokens: vec![0; 2].into_boxed_slice(),
        owner: None,
    };
    let first_server = Arc::new(());
    let second_server = Arc::new(());
    assert!(!key.replace(&[12, 13]));
    assert!(!key.matches(&first_server, &[12, 13]));
    key.publish(&first_server);
    assert!(key.matches(&first_server, &[12, 13]));
    assert!(!key.matches(&first_server, &[12, 14]));
    assert!(!key.matches(&second_server, &[12, 13]));

    assert!(key.replace(&[12, 13]));
    assert!(!key.matches(&first_server, &[12, 13]));
    assert!(!key.matches(&second_server, &[12, 13]));
    key.publish(&second_server);
    assert!(!key.matches(&first_server, &[12, 13]));
    assert!(key.matches(&second_server, &[12, 13]));
}
