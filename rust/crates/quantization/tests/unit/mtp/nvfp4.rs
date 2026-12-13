use super::*;

/// Two rows of 128 whose blocks span the scale range: full scale, 1/64, 1/65536 (subnormal scales) and zero.
fn converter_input() -> Vec<f32> {
    let scale = [1.0f32, 1.0 / 64.0, 1.0 / 65536.0, 0.0];
    (0..2u32)
        .flat_map(|row| (0..128u32).map(move |column| ((column * 37 + row * 101) % 61) as f32 - 30.0))
        .enumerate()
        .map(|(index, value)| value / 8.0 * scale[(index % 128 / 16 + index / 128) % 4])
        .collect()
}

/// The bytes of the converter's `quantize_nvfp4_rows` for `converter_input`.
#[rustfmt::skip]
const CODES: &str = "3f6dfad4964f6de0c5175e7ce2b5276efae4964f7df0d5070000000000000000a64f6df9d4075f7ce1c5275e7be2a63f6ef9d4075f7df0c50000000000000000d4065f7de0c5175e7bd2a52f6de9d3960000000000000000b5276efad3964f6de0c4065e7ce1b5275dfad2963e6de9c40000000000000000e2a63f6df9d4064e";
const SCALES: [u8; 16] = [126, 78, 3, 0, 125, 78, 3, 0, 77, 4, 0, 126, 78, 4, 0, 126];

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[test]
fn the_rows_are_the_bytes_the_converter_makes() {
    let out = round(&converter_input(), 2, 128).unwrap();
    assert_eq!(out.len() as u64, bytes(2, 128));
    assert_eq!(hex(&out[..128]), CODES);
    assert_eq!(out[128..256], [0u8; 128], "the gap before the scales is zero");
    assert_eq!(out[256..272], SCALES);
    assert_eq!(out[272..512], [0u8; 240]);
    assert_eq!(out[512..], 985_062_254u32.to_le_bytes());
}

#[test]
fn zeros_make_a_zero_object() {
    let out = round(&[0.0; 256], 2, 128).unwrap();
    assert!(out.iter().all(|byte| *byte == 0));
}

#[test]
fn a_block_at_the_maximum_takes_the_largest_scale_code() {
    let mut values = [0.0f32; 128];
    values[0] = -2688.0;
    values[1] = 2688.0;
    let out = round(&values, 1, 128).unwrap();
    assert_eq!(out[128..136], [0u8; 8], "no block but the first has a scale");
    // global 1, largest 2688 / 6 / 1 = 448 is the last table entry.
    assert_eq!(out[256], 126);
    assert_eq!(out[0], 0x7f, "-6 is code 15, +6 is code 7: low nibble first");
}

#[test]
fn a_tie_goes_to_the_even_index() {
    // 0.25 lies halfway between 0.0 (index 0) and 0.5 (index 1); 2.5 between 2.0 (4) and 3.0 (5); 5.0 between 4.0
    // (6) and 6.0 (7).
    assert_eq!(round_to_table(0.25, &E2M1), 0);
    assert_eq!(round_to_table(0.75, &E2M1), 2);
    assert_eq!(round_to_table(2.5, &E2M1), 4);
    assert_eq!(round_to_table(5.0, &E2M1), 6);
    assert_eq!(round_to_table(100.0, &E2M1), 7);
    assert_eq!(round_to_table(-1.0, &E2M1), 0);
}

#[test]
fn the_scale_table_is_ascending_and_ends_at_448() {
    assert!(E4M3.windows(2).all(|pair| pair[0] < pair[1]));
    assert_eq!((E4M3[0], E4M3[126]), (0.0, 448.0));
    assert_eq!(E4M3[1], 2.0f32.powi(-9));
}

#[test]
fn a_row_that_is_not_a_multiple_of_128_or_a_wrong_count_is_refused() {
    assert_eq!(round(&[0.0; 64], 1, 64), Err(Nvfp4Error::RowLength(64)));
    assert_eq!(
        round(&[0.0; 100], 1, 128),
        Err(Nvfp4Error::Count {
            values: 100,
            rows: 1,
            columns: 128
        })
    );
}
