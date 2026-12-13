use super::*;
use crate::stages::InputRecordRef;

#[test]
fn a_batch_keeps_one_position_per_segment_after_the_ids() {
    let ids: Vec<u32> = (0..5u32).map(|row| 7 + row).collect();
    let bytes = encode_positions(&ids, &[300, 411, 530]);
    let offset = InputRecordRef::position_offset(ids.len()) as usize;
    assert_eq!(bytes.len(), offset + 24);
    for (index, position) in [300u64, 411, 530].iter().enumerate() {
        assert_eq!(
            bytes[offset + 8 * index..offset + 8 * index + 8],
            position.to_ne_bytes()
        );
    }
    assert_eq!(
        encode_positions(&ids, &[9]),
        encode(&ids, 9),
        "one segment is the single record"
    );
}

#[test]
fn the_ids_come_first_and_the_position_follows_at_an_eight_byte_boundary() {
    for rows in [1usize, 2, 3, 5, 8, 512] {
        let ids: Vec<u32> = (0..rows as u32).map(|row| 1000 + row).collect();
        let bytes = encode(&ids, 0x0123_4567_89ab_cdef);
        let offset = InputRecordRef::position_offset(rows) as usize;
        assert_eq!(offset % 8, 0);
        assert_eq!(bytes.len(), offset + 8, "{rows} rows");
        for (row, id) in ids.iter().enumerate() {
            assert_eq!(bytes[row * 4..row * 4 + 4], id.to_ne_bytes());
        }
        assert_eq!(bytes[offset..], 0x0123_4567_89ab_cdefu64.to_ne_bytes());
        assert!(
            bytes[rows * 4..offset].iter().all(|byte| *byte == 0),
            "the padding is zero"
        );
    }
}
