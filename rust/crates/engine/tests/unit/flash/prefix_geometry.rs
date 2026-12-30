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

#[test]
fn copying_a_nonempty_qsa_tail_restores_its_bytes_in_a_different_physical_slot() {
    let spec = SequenceSpec {
        layers: vec![LayerSizes::Attention],
        max_tokens: 1024,
        ple_history_bytes: 0,
    };
    let geometry = Geometry::new(&spec, 259, 256, KvFormat::Fp8, 0).unwrap();
    let pointer = |offset| {
        // SAFETY: these addresses index the test's byte arena and are never dereferenced as device pointers.
        unsafe { DevicePtr::from_raw(offset) }
    };
    let source = SequenceLayout::over(&spec, pointer(256)).unwrap();
    let destination = SequenceLayout::over(&spec, pointer(0x40_0000)).unwrap();
    let packed = pointer(0x80_0000);
    let tail = |layout: &SequenceLayout, slot| {
        let Some(LayerState::Attention(qsa)) = layout.layer(0) else {
            panic!("expected sparse attention")
        };
        let start = qsa.buffers().tails.offset(slot * QsaBuffers::TAIL_BYTES).get() as usize;
        start..start + QsaBuffers::TAIL_BYTES as usize
    };
    let mut bytes = vec![0u8; 0x80_0000 + geometry.device_bytes as usize];
    let expected: Vec<u8> = (0..QsaBuffers::TAIL_BYTES)
        .map(|offset| (offset % 251 + 1) as u8)
        .collect();
    bytes[tail(&source, 1)].copy_from_slice(&expected);
    bytes[tail(&source, 0)].fill(252);
    bytes[tail(&destination, 1)].fill(253);

    let plane = 256 * 272;
    let mut copy = |destination: DevicePtr, source: DevicePtr, count: u64| {
        let from = source.get() as usize;
        bytes.copy_within(from..from + count as usize, destination.get() as usize);
        Ok(())
    };
    geometry
        .transfer(
            |span| {
                span.address(&source, 1, plane, |_, page| {
                    Some(pointer(0x20_0000 + page as u64 * 2 * plane))
                })
            },
            packed,
            false,
            &mut copy,
        )
        .unwrap();
    let destination_tail = tail(&destination, 0);
    let restore = |copy: &mut dyn FnMut(DevicePtr, DevicePtr, u64) -> Result<(), String>| {
        geometry
            .transfer(
                |span| {
                    span.address(&destination, 0, plane, |_, page| {
                        Some(pointer(0x60_0000 + page as u64 * 2 * plane))
                    })
                },
                packed,
                true,
                copy,
            )
            .unwrap();
    };
    let mut omit_raw_copy = |destination: DevicePtr, source: DevicePtr, count: u64| {
        if !destination_tail.contains(&(destination.get() as usize)) {
            copy(destination, source, count)?;
        }
        Ok(())
    };
    restore(&mut omit_raw_copy);
    assert_ne!(
        &bytes[destination_tail.clone()],
        expected.as_slice(),
        "the control that omits the raw copy must change the restored bytes"
    );
    let mut copy = |destination: DevicePtr, source: DevicePtr, count: u64| {
        let from = source.get() as usize;
        bytes.copy_within(from..from + count as usize, destination.get() as usize);
        Ok(())
    };
    restore(&mut copy);
    assert_eq!(&bytes[destination_tail], expected.as_slice());
    assert!(
        bytes[tail(&destination, 1)].iter().all(|&byte| byte == 253),
        "the distinct raw slot must stay untouched"
    );
}
