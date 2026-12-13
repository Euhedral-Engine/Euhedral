use super::*;

#[test]
fn an_id_is_32_hex_digits_and_differs() {
    let (first, second) = (new_id(), new_id());
    assert_eq!(first.len(), 32);
    assert!(first.bytes().all(|byte| byte.is_ascii_hexdigit()));
    assert_ne!(first, second);
}

#[test]
fn a_negative_top_k_is_no_limit() {
    let sampling = Sampling {
        temperature: 0.0,
        top_k: -1,
        top_p: 1.0,
        seed: Some(-1),
        greedy: true,
    };
    let config = sampling_config(&sampling);
    assert_eq!((config.top_k, config.seed), (0, u64::MAX));
}
