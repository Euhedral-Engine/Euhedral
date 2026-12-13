use super::*;

#[test]
fn the_natural_order_is_the_identity_and_act_order_is_stable_by_decreasing_importance() {
    let importance = [1.0, 3.0, 3.0, 0.0, 2.0];
    assert_eq!(column_order(&importance, false), [0, 1, 2, 3, 4]);
    let order = column_order(&importance, true);
    assert_eq!(order, [1, 2, 4, 0, 3]);
    let position = positions(&order);
    for (place, &column) in order.iter().enumerate() {
        assert_eq!(position[column as usize] as usize, place);
    }
}

#[test]
fn a_dead_column_gets_a_unit_diagonal_and_the_damping_is_a_fraction_of_the_mean() {
    let importance = [4.0, 0.0, 2.0, 2.0];
    let order = column_order(&importance, false);
    // The diagonal is 4, 1, 2, 2: mean 2.25, so a damping of 0.5 adds 1.125.
    assert_eq!(damped_diagonal(&importance, &order, 0.5), [5.125, 2.125, 3.125, 3.125]);
    assert_eq!(dead_columns(&importance, &order), [1]);
    let order = column_order(&importance, true);
    assert_eq!(dead_columns(&importance, &order), [3]);
}

#[test]
fn the_search_refuses_what_the_format_cannot_hold() {
    assert!(Nvfp4Search::new(0, 448.0).is_ok());
    assert!(Nvfp4Search::new(-1, 448.0).is_err());
    assert!(Nvfp4Search::new(2, 0.0).is_err());
    assert!(Nvfp4Search::new(2, 449.0).is_err());
    assert!(Nvfp4Search::new(2, f32::NAN).is_err());
    assert_eq!(Nvfp4Search::default(), Nvfp4Search::new(2, 448.0).unwrap());
}

#[test]
fn formats_carry_their_code_range_and_group() {
    let q3 = Format::of("Q3G64_F16S", "row-split-k128-v1", None).unwrap();
    assert_eq!((q3.group, q3.qmin, q3.qmax, q3.nvfp4), (64, -4, 3, false));
    let raised = Format::of("Q5G64_F16S", "row-split-k128-v1", Some(-3)).unwrap();
    assert_eq!((raised.qmin, raised.qmax), (-3, 15));
    let lowered = Format::of("Q4G64_F16S", "row-split-k128-v1", Some(-20)).unwrap();
    assert_eq!(lowered.qmin, -8);
    let nvfp4 = Format::of("NVFP4", "row-split-k128-sd4-v1", None).unwrap();
    assert_eq!((nvfp4.group, nvfp4.nvfp4, nvfp4.sd4), (16, true, true));
    assert_eq!(nvfp4.state_layout(), "row-split-k128-sd4-v1");
    assert_eq!(q3.state_layout(), "row-split-k128-v1");
    assert_eq!(
        Format::of("Q9", "x", None),
        Err(FormatError::UnknownFormat("Q9".to_string()))
    );
}
