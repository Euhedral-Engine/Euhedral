use super::*;

const ADDRESS: u64 = 0x1000;

fn pointer(address: u64) -> DevicePtr {
    // SAFETY: the planners only carry the address into the arguments; nothing dereferences it.
    unsafe { DevicePtr::from_raw(address) }
}

#[test]
fn a_mirror_covers_every_element_of_the_matrix_with_one_thread() {
    let (launch, _) = plan_mirror_upper(pointer(ADDRESS), 1100).unwrap();
    assert!(u64::from(launch.grid.x) * u64::from(launch.block.x) >= 1100 * 1100);
    assert!(u64::from(launch.grid.x - 1) * u64::from(launch.block.x) < 1100 * 1100);
}

#[test]
fn a_mirror_with_no_matrix_or_no_columns_is_refused() {
    assert!(plan_mirror_upper(pointer(0), 8).is_err());
    assert!(plan_mirror_upper(pointer(ADDRESS), 0).is_err());
    assert!(plan_mirror_upper(pointer(ADDRESS), u32::MAX).is_err());
}

#[test]
fn a_gather_gives_one_thread_to_each_eight_values_and_refuses_a_ragged_width() {
    let (launch, _) = plan_gather_rows(pointer(ADDRESS), pointer(ADDRESS), 5, 24, pointer(ADDRESS)).unwrap();
    assert!(u64::from(launch.grid.x) * u64::from(launch.block.x) >= 15);
    assert!(plan_gather_rows(pointer(ADDRESS), pointer(ADDRESS), 5, 20, pointer(ADDRESS)).is_err());
    assert!(plan_gather_rows(pointer(ADDRESS), pointer(ADDRESS), 0, 24, pointer(ADDRESS)).is_err());
    assert!(plan_gather_rows(pointer(ADDRESS), pointer(0), 5, 24, pointer(ADDRESS)).is_err());
}
