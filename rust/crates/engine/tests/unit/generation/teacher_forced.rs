use super::*;

#[test]
fn a_one_row_run_needs_the_readback_its_sink_takes() {
    assert_eq!(forced_refusal(1, false, true, false, 4), None);
    assert_eq!(forced_refusal(1, true, false, true, 4), None);
    assert!(forced_refusal(1, false, false, true, 4).is_some());
    assert!(forced_refusal(1, true, true, false, 4).is_some());
    assert!(
        forced_refusal(0, false, false, false, 0).is_some(),
        "a sequence with none"
    );
}

#[test]
fn a_multi_row_run_is_refused_with_the_hidden_state_or_past_the_rows_held() {
    assert_eq!(forced_refusal(4, false, true, true, 4), None);
    assert!(forced_refusal(4, true, true, true, 4).unwrap().contains("hidden state"));
    let wide = forced_refusal(5, false, true, true, 4).unwrap();
    assert!(wide.contains('4') && wide.contains('5'), "{wide}");
    assert!(forced_refusal(2, false, false, false, 0).is_some());
}
