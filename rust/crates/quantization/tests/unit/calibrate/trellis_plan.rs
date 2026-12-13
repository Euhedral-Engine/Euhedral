use super::*;

fn placement(object: &str, object_row: u64, linear_row: u64, rows: u64) -> Placement {
    Placement {
        object: object.to_owned(),
        object_row,
        linear_row,
        rows,
    }
}

#[test]
fn a_linear_in_the_middle_of_an_object_is_copied_from_its_rows() {
    // k = 4: a row is 8 bytes. The linear's 3 rows are rows 5..8 of the object.
    let copies = row_copies(&[placement("o", 5, 0, 3)], 3, 4).unwrap();
    assert_eq!(
        copies,
        [RowCopy {
            object: "o".to_owned(),
            object_offset: 40,
            linear_offset: 0,
            bytes: 24
        }]
    );
}

#[test]
fn a_linear_split_over_objects_is_copied_piece_by_piece_to_its_own_rows() {
    let copies = row_copies(&[placement("a", 0, 0, 2), placement("b", 7, 2, 2)], 4, 4).unwrap();
    assert_eq!(
        (
            copies[1].object.as_str(),
            copies[1].object_offset,
            copies[1].linear_offset
        ),
        ("b", 56, 16)
    );
    assert_eq!(copies.iter().map(|copy| copy.bytes).sum::<u64>(), 32);
}

#[test]
fn placements_that_leave_a_row_out_or_place_one_twice_or_run_past_the_linear_are_refused() {
    assert!(
        row_copies(&[placement("o", 0, 0, 2)], 3, 4).is_err(),
        "row 2 is nowhere"
    );
    assert!(
        row_copies(&[placement("o", 0, 0, 2), placement("p", 0, 1, 2)], 3, 4).is_err(),
        "row 1 twice"
    );
    assert!(row_copies(&[placement("o", 0, 2, 2)], 3, 4).is_err(), "past the end");
    assert!(row_copies(&[], 3, 4).is_err(), "a linear no object holds");
}

#[test]
fn the_lanes_that_fit_are_bound_by_the_scarcer_memory_and_by_the_most() {
    assert_eq!(lanes_that_fit((10, 1), (35, 100), 8), Some(3));
    assert_eq!(lanes_that_fit((10, 10), (100, 25), 8), Some(2));
    assert_eq!(lanes_that_fit((10, 0), (1000, 0), 4), Some(4));
    assert_eq!(lanes_that_fit((10, 1), (9, 100), 8), None, "not one fits");
}

#[test]
fn a_layer_holds_a_gathered_and_a_decoded_copy_of_each_weight() {
    assert_eq!(held_bytes([10, 5]), 60);
    assert_eq!(held_bytes([]), 0);
}

#[test]
fn the_words_are_written_as_the_same_bits_read_signed() {
    let out = written(vec![0xFFFF, 0x8000, 1], vec![7], vec![9, 9]);
    assert_eq!(out.trellis, [-1, i16::MIN, 1]);
    assert_eq!((out.suh, out.svh), (vec![7], vec![9, 9]));
}
