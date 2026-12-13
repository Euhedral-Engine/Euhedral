use super::*;

#[test]
fn a_draw_with_no_valid_bound_is_refused_naming_it() {
    let mut random = Random::new(1);
    for bound in [0, usize::MAX] {
        let refusal = below(&mut random, bound).unwrap_err().to_string();
        assert!(refusal.contains(&bound.to_string()), "{refusal}");
    }
    assert!(below(&mut random, 5).unwrap() < 5);
}
