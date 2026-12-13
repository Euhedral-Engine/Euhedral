use super::*;

#[test]
fn percentiles_interpolate_linearly_like_numpy() {
    let sorted = [1.0, 2.0, 3.0, 4.0];
    assert_eq!(percentile(&sorted, 0.0), 1.0);
    assert_eq!(percentile(&sorted, 50.0), 2.5);
    assert_eq!(percentile(&sorted, 100.0), 4.0);
    assert!((percentile(&sorted, 95.0) - 3.85).abs() < 1e-12);
}

#[test]
fn the_standard_error_is_per_chunk_over_several_chunks_and_per_token_over_one() {
    let tokens = [1.0, 3.0, 5.0, 7.0];
    let chunks = [2.0, 6.0];
    // sqrt(8) / sqrt(2) over the chunks; sqrt(20 / 3) / sqrt(4) over the tokens.
    assert!((standard_error(&chunks, &tokens) - 2.0).abs() < 1e-12);
    assert!((standard_error(&chunks[..1], &tokens) - (20.0f64 / 3.0).sqrt() / 2.0).abs() < 1e-12);
}

#[test]
fn instants_are_utc_to_the_second() {
    assert_eq!(instant(0), "1970-01-01T00:00:00Z");
    assert_eq!(instant(951_782_400 + 86_399), "2000-02-29T23:59:59Z");
    assert_eq!(instant(1_795_000_000), "2026-11-18T11:06:40Z");
}

#[test]
fn the_lines_keep_the_columns_and_the_digits_of_the_java_summary() {
    // Two chunks of two positions: the candidate is worse than the reference by half a nat everywhere, so the sign
    // of the NLL difference shows, and the probability differences are unequal either side of zero, so the sign
    // of those shows.
    let row = |kl: f64, dp: f64| [1.5, 1.0, kl, 1.0, dp];
    let chunk = |a: (f64, f64), b: (f64, f64)| row(a.0, a.1).into_iter().chain(row(b.0, b.1)).collect::<Vec<f64>>();
    let scored = vec![chunk((0.0, -0.2), (0.5, 0.0)), chunk((0.5, 0.0), (1.0, 0.4))];
    let shape = Shape { context: 6, steps: 2 };
    let text = lines(
        "cand",
        "2026-01-01T00:00:00Z",
        Path::new("ref.kld"),
        Path::new("a.edrl"),
        shape,
        &scored,
    )
    .unwrap();
    let rows: Vec<&str> = text.lines().collect();
    assert_eq!(rows[0], "# cand 2026-01-01T00:00:00Z artifact a.edrl reference ref.kld");
    assert_eq!(
        rows[1],
        "2 chunk(s) of 6, 2 forced tokens each (positions 4..5); reference ref.kld"
    );
    assert!(rows[2].starts_with("report"));
    assert_eq!(rows[3], format!("{:<50} {:>9} {:>8}", "ref.kld", "1.00000", "2.7183"));
    let data: Vec<&str> = rows[4].split_whitespace().collect();
    assert_eq!(
        data,
        [
            "cand", "1.50000", "4.4817", "+0.50000", "0.00000", "0.500000", "0.250000", "1.0000", "0.50000", "0.92500",
            "0.98500", "1.0000", "0.00000", "+0.05000", "0.22361", "-0.19400", "+0.38800"
        ]
    );
}

#[test]
fn nothing_is_summarised_without_positions() {
    let shape = Shape { context: 6, steps: 2 };
    assert!(lines("n", "t", Path::new("r"), Path::new("a"), shape, &[]).is_none());
    assert!(lines("n", "t", Path::new("r"), Path::new("a"), shape, &[vec![0.0; 3]]).is_none());
}
