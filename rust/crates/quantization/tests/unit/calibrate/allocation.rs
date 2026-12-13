use super::*;

fn linear(name: &str, layer: usize, numel: u64) -> Linear {
    Linear {
        name: name.to_owned(),
        layer,
        numel,
        priority: 0,
        group: name.to_owned(),
    }
}

fn stack() -> Vec<Linear> {
    (0..4)
        .flat_map(|layer| {
            ["up", "down"]
                .into_iter()
                .map(move |role| linear(&format!("layers.{layer}.{role}"), layer, 1 << 20))
        })
        .collect()
}

const ENOUGH: u64 = 1 << 30;

#[test]
fn a_target_the_kernels_have_every_rate_of_is_allocated() {
    let allocation = Allocation::refuse(&stack(), 4, 3.0, ENOUGH).unwrap();
    assert_eq!(allocation.target(), 3.0);
    assert_eq!(allocation.rate("layers.0.up"), Some(3.0));
    assert_eq!(allocation.by_linear().len(), 8);
}

#[test]
fn a_target_that_is_not_a_positive_number_is_refused() {
    for target in [f64::NAN, f64::INFINITY, 0.0, -2.0] {
        assert!(Allocation::refuse(&stack(), 4, target, ENOUGH).is_err(), "{target}");
    }
}

#[test]
fn a_linear_past_the_last_layer_is_refused() {
    let mut linears = stack();
    linears.push(linear("layers.9.up", 9, 1 << 20));
    assert!(Allocation::refuse(&linears, 4, 3.0, ENOUGH).is_err());
}

#[test]
fn a_target_whose_rates_the_kernels_lack_is_refused_naming_the_rate() {
    // 8 bits for every linear: the kernels stop at 6.
    let refused = Allocation::refuse(&stack(), 4, 8.0, ENOUGH).unwrap_err().to_string();
    assert!(refused.contains("8 bits"), "{refused}");
    assert!(Allocation::refuse(&stack(), 4, 1.0, ENOUGH).is_err());
}

fn tile(bits: f64) -> u64 {
    Rate::new(bits).unwrap().scratch_bytes(1)
}

#[test]
fn a_scratch_below_one_tile_of_the_rate_that_needs_most_is_refused() {
    // A tile needs the more scratch the fewer bits it has: a run of 2 bits is bound by its own rate.
    assert!(Allocation::refuse(&stack(), 4, 2.0, tile(2.0)).is_ok());
    let refused = Allocation::refuse(&stack(), 4, 2.0, tile(2.0) - 1)
        .unwrap_err()
        .to_string();
    assert!(refused.contains("--viterbi-scratch-mib"), "{refused}");
}

#[test]
fn the_mtp_rate_counts_towards_the_scratch_when_it_needs_the_most() {
    assert!(Allocation::refuse(&stack(), 4, 6.0, tile(f64::from(MTP_BITS))).is_ok());
    assert!(Allocation::refuse(&stack(), 4, 6.0, tile(f64::from(MTP_BITS)) - 1).is_err());
}

#[test]
fn the_digest_follows_the_rates() {
    let three = Allocation::refuse(&stack(), 4, 3.0, ENOUGH).unwrap();
    let again = Allocation::refuse(&stack(), 4, 3.0, ENOUGH).unwrap();
    let four = Allocation::refuse(&stack(), 4, 4.0, ENOUGH).unwrap();
    assert_eq!(three.digest(), again.digest());
    assert_ne!(three.digest(), four.digest());
}
