use super::*;

#[test]
fn the_same_seed_gives_the_same_space_and_another_seed_a_different_one() {
    let a = Synthetic::new(4, 2, 1.2, 3.0, 7);
    let b = Synthetic::new(4, 2, 1.2, 3.0, 7);
    let c = Synthetic::new(4, 2, 1.2, 3.0, 8);
    assert_eq!(a.priors, b.priors);
    assert_eq!(a.weight, b.weight);
    assert_ne!(a.priors, c.priors);
    assert_eq!(a.objects.len(), 16);
}

#[test]
fn families_and_bands_follow_the_object_names() {
    let space = Synthetic::new(16, 4, 1.2, 3.0, 7);
    assert_eq!(space.family("text/layers/3/mlp/gate_up").unwrap(), 2);
    assert_eq!(space.band("text/layers/0/mlp/down").unwrap(), 0);
    assert_eq!(space.band("text/layers/15/mlp/down").unwrap(), 3);
    assert_eq!(space.band("text/layers/8/mlp/down").unwrap(), 2);
    assert!(space.family("text/layers/3/other").is_err());
    assert!(space.band("mtp").is_err());
}

#[test]
fn a_better_option_everywhere_lowers_the_true_kl() {
    let space = Synthetic::new(8, 2, 1.2, 3.0, 3);
    let uniform = |option| Allocation::new(space.objects.iter().map(|name| (name.clone(), option)).collect());
    let worst = space.truth(&uniform(QuantOption::Trellis2_5)).unwrap();
    let best = space.truth(&uniform(QuantOption::Trellis4_0)).unwrap();
    assert!(best < worst);
    assert!(space.truth(&Allocation::default()).is_err());
}

#[test]
fn a_random_allocation_names_every_object_with_an_offered_option() {
    let space = Synthetic::new(8, 2, 1.2, 3.0, 3);
    let allocation = space.random(&mut Random::new(1), &OPTIONS[..2]).unwrap();
    assert_eq!(allocation.choices().len(), space.objects.len());
    assert!(
        allocation
            .choices()
            .values()
            .all(|option| OPTIONS[..2].contains(option))
    );
    assert!(space.random(&mut Random::new(1), &[]).is_err());
}
