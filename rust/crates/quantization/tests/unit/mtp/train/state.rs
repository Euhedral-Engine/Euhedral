#![allow(clippy::unwrap_used, reason = "a test: a failed unwrap is the failure")]

use super::*;

#[test]
fn the_state_holds_each_parameters_values_and_moments_then_every_gradient() {
    let found = pieces(File::State, &[3, 2], 1 << 20);
    let seen: Vec<_> = found
        .iter()
        .map(|piece| (piece.parameter, piece.part, piece.offset, piece.bytes))
        .collect();
    let at = |bytes: u64| HEADER + bytes;
    assert_eq!(
        seen,
        [
            (0, Part::Values, at(0), 12),
            (0, Part::First, at(12), 12),
            (0, Part::Second, at(24), 12),
            (1, Part::Values, at(36), 8),
            (1, Part::First, at(44), 8),
            (1, Part::Second, at(52), 8),
            (0, Part::Gradient, at(60), 12),
            (1, Part::Gradient, at(72), 8),
        ]
    );
}

#[test]
fn the_best_file_holds_the_values_only() {
    let found = pieces(File::Best, &[3, 2], 1 << 20);
    let seen: Vec<_> = found
        .iter()
        .map(|piece| (piece.parameter, piece.part, piece.offset - HEADER))
        .collect();
    assert_eq!(seen, [(0, Part::Values, 0), (1, Part::Values, 12)]);
}

#[test]
fn a_section_over_a_chunk_is_cut_into_pieces_that_tile_it() {
    let found = pieces(File::Best, &[7], 8);
    let sizes: Vec<_> = found.iter().map(|piece| (piece.inside, piece.bytes)).collect();
    assert_eq!(sizes, [(0, 8), (8, 8), (16, 8), (24, 4)]);
    let mut next = HEADER;
    for piece in &found {
        assert_eq!(piece.offset, next);
        next += piece.bytes as u64;
    }
    assert_eq!(next, HEADER + 28);
}

#[test]
fn no_parameters_have_no_pieces() {
    assert!(pieces(File::State, &[], 8).is_empty());
    assert!(pieces(File::Best, &[0], 8).is_empty());
}

fn parameter(rows: u32, columns: u32, base: u64) -> Parameter {
    Parameter {
        name: "test",
        rows,
        columns,
        values: base,
        gradient: base + 0x1000,
        first: base + 0x2000,
        second: base + 0x3000,
        maximum: None,
    }
}

#[test]
fn a_piece_is_read_from_its_arrays_address_plus_how_far_into_the_array_it_starts() {
    let parameters = [parameter(1, 7, 0x10_0000), parameter(2, 2, 0x20_0000)];
    let placed = place(&parameters, File::State, 8);
    let seen: Vec<_> = placed
        .iter()
        .map(|placed| (placed.piece.parameter, placed.piece.part, placed.address))
        .collect();
    assert_eq!(seen[0], (0, Part::Values, 0x10_0000));
    assert_eq!(seen[1], (0, Part::Values, 0x10_0008));
    assert_eq!(seen[3], (0, Part::Values, 0x10_0018));
    let first_moment = placed
        .iter()
        .find(|p| p.piece.part == Part::First && p.piece.parameter == 1);
    assert_eq!(first_moment.map(|p| p.address), Some(0x20_2000));
    let last = placed.last().unwrap();
    assert_eq!((last.piece.parameter, last.piece.part), (1, Part::Gradient));
    assert_eq!(last.address, 0x20_1008);
}
