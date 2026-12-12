use super::*;
use euhedral_inference_quantization::kld::Row;

fn bf16(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn log_softmax(values: &[f32]) -> Vec<f64> {
    let max = values.iter().copied().fold(f32::MIN, f32::max);
    let sum: f64 = values.iter().map(|value| f64::from(value - max).exp()).sum();
    values.iter().map(|value| f64::from(value - max) - sum.ln()).collect()
}

#[test]
fn a_record_decodes_to_the_log_softmax_within_its_resolution() {
    let values: Vec<f32> = (0..37).map(|i| ((i * 7) % 13) as f32 - 6.0).collect();
    let record = encode_record(&bf16(&values));
    assert_eq!(record.len(), 8 + 2 * 38);
    let row = Row::new(&record, values.len());
    let scale = f64::from(f32::from_le_bytes([record[0], record[1], record[2], record[3]]));
    for (token, expected) in log_softmax(&values).iter().enumerate() {
        assert!(
            (row.log_p(token) - expected).abs() <= scale / 2.0 + 1e-6,
            "token {token}: {} against {expected}",
            row.log_p(token)
        );
    }
    // The largest logit is the largest code.
    let top = (0..values.len())
        .max_by(|a, b| row.log_p(*a).total_cmp(&row.log_p(*b)))
        .unwrap();
    assert_eq!(values[top], 6.0);
}

#[test]
fn entries_more_than_sixteen_below_the_largest_are_clamped_to_the_minimum() {
    let record = encode_record(&bf16(&[10.0, 9.0, -30.0, -100.0]));
    let row = Row::new(&record, 4);
    let minimum = f64::from(f32::from_le_bytes([record[4], record[5], record[6], record[7]]));
    assert_eq!(row.log_p(2), minimum);
    assert_eq!(row.log_p(3), minimum);
    assert!(row.log_p(1) > minimum);
    // The window spans exactly 16 nats when something is clamped.
    let scale = f64::from(f32::from_le_bytes([record[0], record[1], record[2], record[3]]));
    assert!((scale * 65535.0 - 16.0).abs() < 1e-3);
}

#[test]
fn a_flat_row_has_no_scale_and_every_entry_is_uniform() {
    let record = encode_record(&bf16(&[2.0; 5]));
    let row = Row::new(&record, 5);
    assert_eq!(&record[..4], &0.0f32.to_le_bytes());
    for token in 0..5 {
        assert!((row.log_p(token) - (-(5.0f64).ln())).abs() < 1e-6);
    }
    // Odd vocabulary: the last padding code is zero.
    assert_eq!(record.len(), 8 + 2 * 6);
    assert_eq!(&record[record.len() - 2..], &[0, 0]);
}

#[test]
fn chunks_are_consecutive_and_the_limit_is_checked() {
    let tokens: Vec<u32> = (0..25).collect();
    let all = split_chunks(&tokens, 10, 0).unwrap();
    assert_eq!(all, vec![(0..10).collect::<Vec<u32>>(), (10..20).collect()]);
    assert_eq!(split_chunks(&tokens, 10, 1).unwrap().len(), 1);
    assert!(matches!(
        split_chunks(&tokens, 10, 3),
        Err(ReferenceError::Refused(message)) if message.contains("30 tokens")
    ));
    assert!(matches!(split_chunks(&tokens, 30, 0), Err(ReferenceError::Refused(_))));
    assert!(matches!(split_chunks(&tokens, 3, 0), Err(ReferenceError::Refused(_))));
}

#[test]
fn a_control_token_is_refused_unless_the_text_may_hold_it() {
    let tokens = [1, 2, 99, 3];
    let refused = refuse_control(&tokens, |token| token == 99, |token| format!("<{token}>"));
    assert!(matches!(refused, Err(ReferenceError::Refused(message)) if message.contains("<99>")));
    assert!(refuse_control(&[1, 2, 3], |token| token == 99, |_| String::new()).is_ok());
}
