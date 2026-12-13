use super::*;

fn geometry(step: &Step) -> ((u32, u32), u32) {
    let launch = step.launch();
    ((launch.grid.x, launch.grid.y), launch.block.x)
}

#[test]
fn the_strip_error_covers_every_element_of_the_strip() {
    let error = plan_strip_error(64, 128, 512, 16, 192, 3).unwrap();
    assert_eq!(geometry(&error), ((32, 1), 256));
}

#[test]
fn a_grid_taller_than_the_device_allows_is_refused() {
    assert!(matches!(
        plan_hessian_product(64, 128, 70_000, 0.5),
        Err(TrellisError::GridTooTall { .. })
    ));
    assert!(matches!(
        plan_scale_floats(64, 70_000, 4, 128, Axis::Rows, Scaling::Multiply),
        Err(TrellisError::GridTooTall { .. })
    ));
}

#[test]
fn a_null_address_is_refused_except_the_feedback_of_a_strip() {
    assert!(matches!(
        plan_copy_floats(0, 128, 4),
        Err(TrellisError::NullAddress("src"))
    ));
    assert!(plan_strip_gather_sum(64, 0, 512, 0, 128).is_ok());
    assert!(matches!(
        plan_strip_gather_sum(0, 0, 512, 0, 128),
        Err(TrellisError::NullAddress("w"))
    ));
}

#[test]
fn the_diagonal_blocks_need_a_multiple_of_sixteen() {
    assert!(matches!(
        plan_invert_diagonal_blocks(64, 1020, 128),
        Err(TrellisError::NotMultiple { .. })
    ));
}
