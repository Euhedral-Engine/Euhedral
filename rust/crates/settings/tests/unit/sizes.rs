use super::*;

#[test]
fn sizes_parse() {
    assert_eq!(ByteSize::parse("4GiB"), Ok(ByteSize(4_294_967_296)));
    assert_eq!(ByteSize::parse("700MiB"), Ok(ByteSize(734_003_200)));
    assert_eq!(ByteSize::parse("1048576"), Ok(ByteSize(1_048_576)));
    assert_eq!(ByteSize::parse("1KiB"), Ok(ByteSize(1024)));
    assert_eq!(ByteSize::parse("2 MiB"), Ok(ByteSize::mib(2)));
    assert_eq!(ByteSize::parse("0"), Ok(ByteSize(0)));
    assert_eq!(ByteSize::parse("8388607TiB"), Ok(ByteSize(8_388_607 << 40)));
}

#[test]
fn bad_sizes_are_errors() {
    for text in [
        "1.5GiB",
        "4GB",
        "99999999999TiB",
        "",
        "GiB",
        "-1",
        "1gib",
        "99999999999999999999",
    ] {
        assert!(ByteSize::parse(text).is_err(), "{text}");
    }
}

#[test]
fn durations_parse() {
    assert_eq!(parse_duration("10s"), Ok(Duration::from_secs(10)));
    assert_eq!(parse_duration("30m"), Ok(Duration::from_secs(1800)));
    assert_eq!(parse_duration("1000ms"), Ok(Duration::from_secs(1)));
    assert_eq!(parse_duration("2h"), Ok(Duration::from_secs(7200)));
    assert_eq!(parse_duration("0"), Ok(Duration::ZERO));
    assert_eq!(
        parse_duration("9223372036854775807ms"),
        Ok(Duration::from_millis(i64::MAX as u64))
    );
}

#[test]
fn bad_durations_are_errors() {
    for text in [
        "10",
        "1.5s",
        "1d",
        "",
        "s",
        "-1s",
        "99999999999999999999s",
        "18446744073709551615h",
    ] {
        assert!(parse_duration(text).is_err(), "{text}");
    }
}
