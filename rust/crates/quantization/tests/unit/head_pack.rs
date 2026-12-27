#![allow(clippy::unwrap_used, reason = "test fixtures: an invalid fixture fails the test")]
#![allow(
    clippy::disallowed_methods,
    reason = "test fixtures: small local files are read and written synchronously"
)]

use super::*;
use std::fs;
use std::io::Cursor;

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn source(raw: &[u8], width: usize) -> Source {
    Source {
        offset: 0,
        rows: raw.len() / (width * 2),
        width,
        crc32: crc32fast::hash(raw),
    }
}

#[test]
fn the_pack_is_planar_and_rounds_signed_ties_to_even() {
    let raw = bf16_bytes(&[
        127., 0.5, 1.5, 2.5, -0.5, -1.5, -2.5, -127., 0., -0., 0., 0., 0., 0., 0., 0.,
    ]);
    let head = source(&raw, 8);
    let mut out = Cursor::new(Vec::new());
    let summary = stream(&mut &raw[..], &mut out, &head).unwrap();
    let bytes = out.into_inner();
    assert_eq!(summary.bytes, 24);
    assert_eq!(bytes[..8], [127, 0, 2, 2, 0, 254, 254, 129]);
    assert_eq!(bytes[8..16], [0; 8]);
    assert_eq!(bytes[16..20], 1f32.to_le_bytes());
    assert_eq!(bytes[20..24], 1f32.to_le_bytes());
}

#[test]
fn invalid_or_incomplete_payloads_leave_no_first_publication() {
    let folder = tempfile::tempdir().unwrap();
    let dst = folder.path().join("head.int8");
    let mut raw = bf16_bytes(&vec![1.; CHUNK_ROWS * 2]);
    raw.extend(bf16_bytes(&[1., f32::INFINITY]));
    let spec = source(&raw, 2);
    let check = |_: &HeadPack| Ok(());
    let error = publish(&mut &raw[..], &spec, &dst, check).err().unwrap();
    assert!(error.to_string().contains("row 128"));
    assert_eq!(folder.path().read_dir().unwrap().count(), 0);
    let short = &raw[..raw.len() - 1];
    let error = publish(&mut &short[..], &spec, &dst, check).err().unwrap();
    assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
    assert_eq!(folder.path().read_dir().unwrap().count(), 0);
}

#[test]
fn a_crc_mismatch_or_a_moved_source_leaves_no_destination() {
    let folder = tempfile::tempdir().unwrap();
    let dst = folder.path().join("head.int8");
    let raw = bf16_bytes(&[2., -2.]);
    let mut spec = source(&raw, 2);
    spec.crc32 ^= 1;
    let error = publish(&mut &raw[..], &spec, &dst, |_| Ok(())).err().unwrap();
    assert!(error.to_string().contains("actual source payload CRC"));
    assert_eq!(folder.path().read_dir().unwrap().count(), 0);
    spec.crc32 ^= 1;
    assert!(publish(&mut &raw[..], &spec, &dst, |_| Err(invalid("source changed"))).is_err());
    assert_eq!(folder.path().read_dir().unwrap().count(), 0);
}

#[test]
fn existing_destinations_and_a_winning_concurrent_writer_are_preserved() {
    let folder = tempfile::tempdir().unwrap();
    let dst = folder.path().join("head.int8");
    let raw = bf16_bytes(&[2., -2.]);
    let spec = source(&raw, 2);
    fs::write(&dst, b"first").unwrap();
    assert_eq!(
        publish(&mut &raw[..], &spec, &dst, |_| Ok(())).err().unwrap().kind(),
        io::ErrorKind::AlreadyExists
    );
    assert_eq!(fs::read(&dst).unwrap(), b"first");
    fs::remove_file(&dst).unwrap();
    let error = publish(&mut &raw[..], &spec, &dst, |_| fs::write(&dst, b"winner"))
        .err()
        .unwrap();
    assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
    assert_eq!(fs::read(&dst).unwrap(), b"winner");
    assert_eq!(folder.path().read_dir().unwrap().count(), 1);
}

#[test]
fn write_errors_surface_without_claiming_a_completed_pack() {
    #[derive(Default)]
    struct FailScale(Cursor<Vec<u8>>);
    impl Seek for FailScale {
        fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
            self.0.seek(pos)
        }
    }
    impl Write for FailScale {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self.0.position() > 0 {
                return Err(io::Error::other("injected scale-plane write error"));
            }
            self.0.write(bytes)
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let raw = bf16_bytes(&[2., -2.]);
    let error = stream(&mut &raw[..], &mut FailScale::default(), &source(&raw, 2))
        .err()
        .unwrap();
    assert_eq!(error.to_string(), "injected scale-plane write error");
}

#[test]
fn only_the_frozen_bf16_output_head_descriptor_is_admitted() {
    let mut tensor = FlashTensor {
        name: HEAD.to_owned(),
        shape: vec![ROWS, WIDTH],
        dtype: TensorDataType::Bf16,
        format: WeightFormat::Bf16,
        layout: WeightLayout::ContiguousLeV1,
        group: ComponentGroup::OutputHead,
        offset: 4096,
        bytes: ROWS * WIDTH * 2,
        crc32: SOURCE_CRC32,
    };
    let limit = tensor.offset + tensor.bytes;
    assert!(source_tensor(&tensor, limit).is_ok());
    assert!(source_tensor(&tensor, limit - 1).is_err());
    tensor.group = ComponentGroup::TokenEmbedding;
    assert!(source_tensor(&tensor, limit).is_err());
    tensor.group = ComponentGroup::OutputHead;
    tensor.crc32 ^= 1;
    assert!(source_tensor(&tensor, limit).is_err());
    tensor.crc32 = SOURCE_CRC32;
    tensor.shape.swap(0, 1);
    assert!(source_tensor(&tensor, limit).is_err());
}
