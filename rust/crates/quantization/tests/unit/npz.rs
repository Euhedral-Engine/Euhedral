use super::*;
use crate::npy::{Half, encode_elements};

fn sample() -> Vec<u8> {
    let mut writer = NpzWriter::new(Vec::new());
    writer.add_text("format_name", "NVFP4").unwrap();
    writer
        .add_array(
            "shape",
            Dtype::I8,
            &[2],
            &[4, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0],
        )
        .unwrap();
    writer
        .add_array("codes", Dtype::U1, &[2, 3], &[1, 2, 3, 4, 5, 6])
        .unwrap();
    writer.finish().unwrap()
}

#[test]
fn members_come_back_in_order_with_their_bytes() {
    let bytes = sample();
    let archive = Npz::parse(&bytes).unwrap();
    let names: Vec<&str> = archive.entries().iter().map(|entry| entry.name.as_str()).collect();
    assert_eq!(names, ["format_name.npy", "shape.npy", "codes.npy"]);
    assert_eq!(archive.array("format_name").unwrap().text().unwrap(), "NVFP4");
    assert_eq!(archive.array("shape").unwrap().to_vec::<i64>().unwrap(), [4, 8]);
    let codes = archive.array("codes").unwrap();
    assert_eq!(codes.shape, [2, 3]);
    assert_eq!(codes.data, [1, 2, 3, 4, 5, 6]);
    assert_eq!(
        archive.entries()[2].bytes,
        encode_elements(&[2, 3], &[1u8, 2, 3, 4, 5, 6]).unwrap()
    );
    assert!(matches!(archive.array("table"), Err(NpzError::Missing(_))));
}

#[test]
fn the_same_members_give_the_same_bytes() {
    assert_eq!(sample(), sample());
}

#[test]
fn an_empty_archive_is_an_end_of_directory() {
    let bytes = NpzWriter::new(Vec::new()).finish().unwrap();
    assert_eq!(bytes.len(), 22);
    assert!(Npz::parse(&bytes).unwrap().entries().is_empty());
}

#[test]
fn a_damaged_member_fails_its_checksum() {
    let mut bytes = sample();
    let at = bytes.windows(4).position(|window| window == [1, 2, 3, 4]).unwrap();
    bytes[at] = 9;
    assert!(matches!(Npz::parse(&bytes), Err(NpzError::Checksum(_))));
}

#[test]
fn data_that_does_not_fit_the_shape_is_refused() {
    let mut writer = NpzWriter::new(Vec::new());
    assert!(writer.add_array("x", Dtype::F2, &[3], &[0; 4]).is_err());
    assert!(writer.add_array("x", Dtype::F2, &[2], &[0; 4]).is_ok());
    let bytes = writer.finish().unwrap();
    let half = Npz::parse(&bytes)
        .unwrap()
        .array("x")
        .unwrap()
        .to_vec::<Half>()
        .unwrap();
    assert_eq!(half.len(), 2);
}

#[test]
fn truncated_archives_are_errors() {
    let bytes = sample();
    for cut in [0, 10, bytes.len() - 1, bytes.len() - 30] {
        assert!(Npz::parse(&bytes[..cut]).is_err());
    }
}
