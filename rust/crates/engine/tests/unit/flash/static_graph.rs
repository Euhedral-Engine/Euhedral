use super::*;

#[test]
fn only_scored_single_row_decode_uses_the_device_route() {
    let mut step = Step {
        id: 0,
        tokens: vec![7],
        score: Score::Device,
        prefill: false,
        fresh: false,
    };
    assert!(device_route_eligible(&step, false));
    assert!(!device_route_eligible(&step, true));
    step.prefill = true;
    assert!(!device_route_eligible(&step, false));
    step.prefill = false;
    step.fresh = true;
    assert!(!device_route_eligible(&step, false));
    step.fresh = false;
    step.tokens.push(3);
    assert!(!device_route_eligible(&step, false));
    step.tokens.pop();
    step.score = Score::Host;
    assert!(device_route_eligible(&step, false));
    step.score = Score::None;
    assert!(!device_route_eligible(&step, false));
}

#[test]
fn selection_requires_every_layer_to_retire_with_a_success_status() {
    assert_eq!(route_failure(|_| 0), Ok(()));
    assert!(
        route_failure(|layer| if layer == 39 { u32::MAX } else { 0 })
            .expect_err("unwritten last status")
            .contains("layer 39")
    );
    assert!(
        route_failure(|layer| if layer >= 7 { 2 } else { 0 })
            .expect_err("refused layer")
            .contains("layer 7")
    );
}
