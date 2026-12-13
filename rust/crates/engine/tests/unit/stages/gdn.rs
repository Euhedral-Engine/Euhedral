use super::*;

fn address(address: u64) -> DevicePtr {
    // SAFETY: the address is only compared, never dereferenced.
    unsafe { DevicePtr::from_raw(address) }
}

#[test]
fn each_segment_gets_the_whole_control_slot_at_its_start_position_and_its_rows_scalars() {
    // (row offset, start position): the offset counts rows of the quantum, the position rows of the sequence.
    for (row_offset, start_position) in [(0, 4096), (7, 0), (40, 16)] {
        let (scalars, control) = segment_arguments(row_offset, start_position, 48, address(0x4000), 48 * 3328 * 3);
        assert_eq!(scalars, row_offset * 48 * 4);
        assert_eq!(control.pointer, address(0x4000));
        assert_eq!(control.bytes, 48 * 3328 * 3);
        assert_eq!(control.start_row, start_position);
    }
}

#[test]
fn the_recurrence_scale_is_the_float_of_the_double_root() {
    assert_eq!(output_scale(128), (1.0f64 / 128f64.sqrt()) as f32);
    assert_eq!(output_scale(128), 0.088_388_346);
}
