use super::*;

#[test]
fn header_of_a_matrix_is_padded_to_64_bytes() {
    let bytes = header(Dtype::F4, &[2, 3]).unwrap();
    assert_eq!(bytes.len() % 64, 0);
    assert_eq!(&bytes[..10], &[0x93, b'N', b'U', b'M', b'P', b'Y', 1, 0, 118, 0]);
    let text = from_utf8(&bytes[10..]).unwrap();
    assert!(text.starts_with("{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }"));
    assert!(text.ends_with(" \n"));
}

#[test]
fn one_dimension_has_a_trailing_comma_and_a_scalar_none() {
    let vector = header(Dtype::I8, &[5]).unwrap();
    assert!(from_utf8(&vector[10..]).unwrap().contains("'shape': (5,), }"));
    let scalar = header(Dtype::F4, &[]).unwrap();
    assert!(from_utf8(&scalar[10..]).unwrap().contains("'shape': (), }"));
}

#[test]
fn every_type_round_trips() {
    let bytes = encode_elements(&[2, 2], &[1i16, -2, 3, i16::MIN]).unwrap();
    assert_eq!(
        Npy::parse(&bytes).unwrap().to_vec::<i16>().unwrap(),
        [1, -2, 3, i16::MIN]
    );
    let bytes = encode_elements(&[3], &[Half(0x3c00), Half(0), Half(0xffff)]).unwrap();
    assert_eq!(
        Npy::parse(&bytes).unwrap().to_vec::<Half>().unwrap(),
        [Half(0x3c00), Half(0), Half(0xffff)]
    );
    let bytes = encode_elements(&[], &[1.5f32]).unwrap();
    assert_eq!(Npy::parse(&bytes).unwrap().to_vec::<f32>().unwrap(), [1.5]);
    let bytes = encode_elements(&[2], &[i64::MIN, 7]).unwrap();
    assert_eq!(Npy::parse(&bytes).unwrap().to_vec::<i64>().unwrap(), [i64::MIN, 7]);
    let bytes = encode_elements(&[2], &[-5i32, 9]).unwrap();
    assert_eq!(Npy::parse(&bytes).unwrap().to_vec::<i32>().unwrap(), [-5, 9]);
    let bytes = encode_elements(&[2], &[-5i8, 9]).unwrap();
    assert_eq!(Npy::parse(&bytes).unwrap().to_vec::<i8>().unwrap(), [-5, 9]);
    let bytes = encode_elements(&[2], &[250u8, 9]).unwrap();
    assert_eq!(Npy::parse(&bytes).unwrap().to_vec::<u8>().unwrap(), [250, 9]);
}

#[test]
fn text_round_trips() {
    let bytes = encode_text("NVFP4").unwrap();
    let npy = Npy::parse(&bytes).unwrap();
    assert_eq!(npy.dtype, Dtype::Unicode(5));
    assert!(npy.shape.is_empty());
    assert_eq!(npy.text().unwrap(), "NVFP4");
    assert!(encode_text("").is_err());
}

#[test]
fn a_wrong_type_or_length_is_an_error() {
    let bytes = encode_elements(&[2], &[1i32, 2]).unwrap();
    assert!(matches!(
        Npy::parse(&bytes).unwrap().to_vec::<f32>(),
        Err(NpyError::WrongType { .. })
    ));
    assert!(matches!(
        encode(Dtype::I4, &[3], &[0; 8]),
        Err(NpyError::DataLength { expected: 12, found: 8 })
    ));
    assert!(matches!(
        Npy::parse(&bytes[..bytes.len() - 1]),
        Err(NpyError::DataLength { .. })
    ));
}

#[test]
fn broken_headers_are_errors() {
    assert!(Npy::parse(b"hello world, not an array").is_err());
    assert!(Npy::parse(&[0x93, b'N', b'U', b'M', b'P', b'Y', 1, 0, 255, 255]).is_err());
    let mut fortran = header(Dtype::F4, &[0]).unwrap();
    let text = String::from_utf8(fortran.split_off(10))
        .unwrap()
        .replace("False", "True ");
    fortran.extend_from_slice(text.as_bytes());
    assert!(matches!(Npy::parse(&fortran), Err(NpyError::Unsupported(_))));
    let mut other = header(Dtype::F4, &[0]).unwrap();
    let text = String::from_utf8(other.split_off(10)).unwrap().replace("<f4", "<c8");
    other.extend_from_slice(text.as_bytes());
    assert!(matches!(Npy::parse(&other), Err(NpyError::Unsupported(_))));
}

fn with_descr(descr: &str) -> Vec<u8> {
    let mut bytes = header(Dtype::F4, &[0]).unwrap();
    let text = String::from_utf8(bytes.split_off(10)).unwrap().replace("<f4", descr);
    bytes.extend_from_slice(text.as_bytes());
    bytes
}

#[test]
fn a_text_length_that_overflows_or_is_zero_is_refused() {
    for descr in ["<U0", "<U18446744073709551615", "<U9999999999999", "<U1073741824"] {
        assert!(
            matches!(Npy::parse(&with_descr(descr)), Err(NpyError::Unsupported(_))),
            "{descr}"
        );
    }
    // The largest text the format holds in 32 bits of bytes still parses as a type.
    assert_eq!(Dtype::parse("<U1073741823"), Ok(Dtype::Unicode(1_073_741_823)));
    assert_eq!(Dtype::Unicode(usize::MAX).item_size(), usize::MAX);
}

#[test]
fn a_header_beyond_64_kib_is_an_error() {
    let shape = vec![1u64; 30_000];
    assert!(matches!(header(Dtype::U1, &shape), Err(NpyError::Unsupported(_))));
    assert!(matches!(encode(Dtype::U1, &shape, &[0]), Err(NpyError::Unsupported(_))));
}

#[test]
fn len_counts_elements() {
    let bytes = encode_elements(&[2, 3], &[0i16; 6]).unwrap();
    let array = Npy::parse(&bytes).unwrap();
    assert_eq!(array.len(), 6);
    assert!(!array.is_empty());
}

#[test]
fn version_two_headers_are_read() {
    let v1 = encode_elements(&[2], &[1i32, 2]).unwrap();
    let length = usize::from(u16::from_le_bytes([v1[8], v1[9]]));
    let mut v2 = v1[..6].to_vec();
    v2.extend_from_slice(&[2, 0]);
    v2.extend_from_slice(&(length as u32).to_le_bytes());
    v2.extend_from_slice(&v1[10..]);
    assert_eq!(Npy::parse(&v2).unwrap().to_vec::<i32>().unwrap(), [1, 2]);
}
